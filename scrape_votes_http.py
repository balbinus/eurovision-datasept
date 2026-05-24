"""
Eurovision votes scraper using plain HTTP requests + BeautifulSoup.

Strategy per round:
  1. Fetch the year/round HTML page.
  2. Locate <script src="//pix.eurovisionworld.com/scripts/js/voting/XX.js">.
  3. Fetch that JS file and extract four variables:
       - voting_data        : metadata (which columns are present in voting_point)
       - voting_songs       : artist + title per country (primary contestant source)
       - voting_table_main  : running order, place, points per country for this round
       - voting_point       : per-country vote breakdown
  4. Parse HTML only for country names and non-qualified contestant data
     (the only things not available in the JS).
"""

import argparse
import datetime
import json
import re
import time
from collections import defaultdict

import requests
from bs4 import BeautifulSoup

from contest import Contest
from votes import Votes
from utils import to_csv


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

BASE_URL = "https://eurovisionworld.com"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_sf_num(sf):
    return {"semi-final": "0", "semi-final-1": "1", "semi-final-2": "2"}.get(sf)


def build_page_url(year, contest_round):
    if contest_round == "final":
        return f"{BASE_URL}/eurovision/{year}"
    return f"{BASE_URL}/eurovision/{year}/{contest_round}"


def fetch(session, url, max_attempts=5, retry_delay=5):
    for attempt in range(1, max_attempts + 1):
        try:
            r = session.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
            r.raise_for_status()
            return r
        except Exception as e:
            print(f"  [attempt {attempt}/{max_attempts}] Error fetching {url}: {e}")
            if attempt < max_attempts:
                time.sleep(retry_delay)
    raise RuntimeError(f"Failed to fetch {url} after {max_attempts} attempts")


def extract_js_var(js_text, var_name):
    """
    Extract a JSON value assigned to a JS variable, e.g.:
        voting_data  = {...};
        voting_point = [...];
    Returns the parsed Python object, or None on failure.
    """
    pattern = rf"{re.escape(var_name)}\s*=\s*([^;]+);"
    match = re.search(pattern, js_text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1).strip())
    except json.JSONDecodeError as e:
        print(f"  [error] Could not JSON-parse `{var_name}`: {e}")
        return None


# ---------------------------------------------------------------------------
# JS parsing
# ---------------------------------------------------------------------------

def find_voting_js_url(soup):
    for tag in soup.find_all("script", src=True):
        src = tag["src"]
        if "/voting/" in src:
            return ("https:" + src) if src.startswith("//") else src
    return None


def parse_voting_songs(raw):
    """
    Parse voting_songs into { country_id: (artist, song) }.
    Skips entries whose third element is falsy (e.g. "wld" = rest of the world).

    Raw JS format:
        voting_songs = {
            "gbr": ["Artist Name", "Song Title", 1],
            "wld": ["",           "",            0],  // rest-of-world: skip
            ...
        }
    Index 0: artist name (str)
    Index 1: song title  (str)
    Index 2: participating flag — truthy = real country, falsy = aggregate/skip
    """
    if not raw:
        return {}
    return {
        code: (info[0], info[1])
        for code, info in raw.items()
        if info[2]
    }


def parse_voting_table_main(raw):
    """
    Parse voting_table_main into { country_id: (running, place, total, tele, jury) }.

    Raw JS format:
        voting_table_main = {
            "gbr": [running_order, place, total_pts, tele_pts, jury_pts, qualified_bool, sf_num],
            ...
        }
    Index 0: running order in the show (int)
    Index 1: finishing place           (int)
    Index 2: total points              (int)
    Index 3: televote points           (int, may be 0 when not split)
    Index 4: jury points               (int, may be 0 when not split)
    Index 5: qualified flag            (bool, ignored here)
    Index 6: semi-final number         (int, ignored here)
    """
    if not raw:
        return {}
    return {
        code: (str(v[0]), str(v[1]), str(v[2]), str(v[3]), str(v[4]))
        for code, v in raw.items()
    }


def parse_voting_point(raw, voting_data_meta):
    """
    Parse voting_point into { from_country: { to_country: (total, tele, jury) } }.

    Raw JS format:
        voting_point = [
            [from_id, to_id, <total?>, <jury?>, <tele?>],
            ...
        ]
    Columns after [from_id, to_id] are optional and controlled by voting_data_meta:

    voting_data_meta is a dict (the voting_data JS variable) whose truthy keys
    declare which point columns are present and in what order:
        "point" → total points column is next
        "jury"  → jury points column is next  (comes before tele in the array)
        "tele"  → tele points column is next

    Absent columns are stored as None.
    Storage tuple order is (total, tele, jury) to match contest.votes_to_list().
    """
    if not raw:
        return {}

    has_total = bool(voting_data_meta.get("point"))
    has_jury  = bool(voting_data_meta.get("jury"))
    has_tele  = bool(voting_data_meta.get("tele"))

    votes_dict = defaultdict(dict)
    for entry in raw:
        from_c, to_c = entry[0], entry[1]
        idx = 2
        total = jury = tele = None
        if has_total:
            total = entry[idx]; idx += 1
        if has_jury:
            jury = entry[idx]; idx += 1
        if has_tele:
            tele = entry[idx]

        votes_dict[from_c][to_c] = (total, tele, jury)

    return votes_dict


# ---------------------------------------------------------------------------
# HTML supplemental parsing
# ---------------------------------------------------------------------------

_COUNTRY_NAME_FIXUPS = {
    "United KingdomUK": "United Kingdom",
    "North MacedoniaNorth MacedoniaN.Macedonia": "North Macedonia",
}


def parse_html_contestant_data(soup):
    """
    Parse #voting_table for data not in the JS:
      - country names (full names, not codes) for all rows
      - non-qualified rows (absent from voting_songs / voting_table_main)

    Returns:
        country_names : { country_id: country_name }
        non_qualified : { country_id: { country_name, place } }
    """
    def _extract_country_id(place_flag):
        try:
            return place_flag.find("i")["class"][-1].split("_", 1)[1]
        except (TypeError, IndexError, KeyError, AttributeError):
            return None

    def _extract_place(place_flag):
        tag = place_flag.find("b")
        if tag:
            txt = tag.text.strip()
            return txt if txt.isdigit() else None
        return None

    country_names = {}
    non_qualified = {}

    voting_table = soup.find("div", {"id": "voting_table"})
    if not voting_table:
        return country_names, non_qualified

    tables = voting_table.find_all("table")
    if not tables:
        return country_names, non_qualified

    # First table: qualified — only need country names
    for row in tables[0].find("tbody").find_all("tr"):
        cols = row.find_all("td")
        if len(cols) < 2:
            continue
        country_id = _extract_country_id(cols[0])
        if not country_id:
            print(f"  [warning] Could not extract country_id, skipping row")
            continue
        name = cols[1].text.rstrip(".")
        country_names[country_id] = _COUNTRY_NAME_FIXUPS.get(name, name)

    # Second table: non-qualified — need country name + place
    if len(tables) > 1:
        for row in tables[1].find("tbody").find_all("tr"):
            cols = row.find_all("td")
            if len(cols) < 2:
                continue
            country_id = _extract_country_id(cols[0])
            if not country_id:
                print(f"  [warning] Could not extract country_id, skipping row")
                continue
            name = cols[1].text.rstrip(".")
            name = _COUNTRY_NAME_FIXUPS.get(name, name)
            country_names[country_id] = name
            non_qualified[country_id] = {
                "country_name": name,
                "place": _extract_place(cols[0]),
            }

    return country_names, non_qualified


# ---------------------------------------------------------------------------
# Per-round scrape
# ---------------------------------------------------------------------------

def scrape_round(session, contest, contest_round, max_attempts=5, delay=0):
    url = build_page_url(contest.year, contest_round)
    print(f"Scraping {contest.year} {contest_round}: {url}")

    r = fetch(session, url, max_attempts)
    if delay:
        time.sleep(delay)

    soup = BeautifulSoup(r.text, "html.parser")

    js_url = find_voting_js_url(soup)
    if not js_url:
        print(f"  [error] No voting JS script tag found — skipping round")
        contest.votes[contest_round] = Votes(contest.year, contest_round, {})
        return contest

    print(f"  Voting JS: {js_url}")
    try:
        js_r = fetch(session, js_url, max_attempts)
        if delay:
            time.sleep(delay)
    except RuntimeError as e:
        print(f"  [error] {e}")
        contest.votes[contest_round] = Votes(contest.year, contest_round, {})
        return contest

    js_text = js_r.text

    voting_data_meta = extract_js_var(js_text, "voting_data")
    # voting_data format: { "point": <int>, "jury": <int>, "tele": <int> }
    # Each key is present and truthy when that scoring column exists in voting_point.
    if not voting_data_meta:
        print(f"  [error] Could not parse `voting_data` — skipping round")
        contest.votes[contest_round] = Votes(contest.year, contest_round, {})
        return contest

    songs       = parse_voting_songs(extract_js_var(js_text, "voting_songs"))
    table_main  = parse_voting_table_main(extract_js_var(js_text, "voting_table_main"))
    votes_dict  = parse_voting_point(extract_js_var(js_text, "voting_point"), voting_data_meta)

    country_names, non_qualified_html = parse_html_contestant_data(soup)

    def add_contestant(country_id, artist, song, place, running, total, tele, jury, qualified):
        country_name = country_names.get(country_id, country_id)
        country_obj  = contest.add_country_to_contest(country_id, country_name)
        c = contest.add_contestant_to_contest(contest_round, country_obj, artist, song, None)

        if qualified:
            if contest_round == "final":
                c.running_final     = running
                c.place_contest     = place
                c.place_final       = place
                c.points_final      = total
                c.points_tele_final = tele
                c.points_jury_final = jury
            else:
                c.sf_num         = get_sf_num(contest_round)
                c.running_sf     = running
                c.place_sf       = place
                c.points_sf      = total
                c.points_tele_sf = tele
                c.points_jury_sf = jury
        else:
            c.place_contest = place

        label = contest_round if qualified else f"{contest_round} (non-qualified)"
        print(f"  {contest.year} {country_name} — {artist} — {song}  [{label}]")

    # Qualified contestants: voting_songs × voting_table_main
    for country_id, (artist, song) in songs.items():
        t = table_main.get(country_id, (None, None, None, None, None))
        running, place, total, tele, jury = t
        add_contestant(country_id, artist, song, place, running, total, tele, jury, qualified=True)

    # Non-qualified contestants: HTML second table only
    for country_id, html_data in non_qualified_html.items():
        if country_id not in songs:
            add_contestant(
                country_id, "", "", html_data.get("place"),
                None, None, None, None, qualified=False,
            )

    # Ensure every country referenced in voting_point is registered.
    # Some historical codes (e.g. 'cs' = Serbia & Montenegro in 2006) appear
    # in the vote breakdown but not in voting_songs / voting_table_main.
    for from_c, targets in votes_dict.items():
        if from_c not in contest.countries:
            contest.add_country_to_contest(from_c, country_names.get(from_c, from_c))
        for to_c in targets:
            if to_c not in contest.countries:
                contest.add_country_to_contest(to_c, country_names.get(to_c, to_c))

    contest.votes[contest_round] = Votes(contest.year, contest_round, votes_dict)
    return contest


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def get_rounds(year):
    if year < 2004:
        return ["final"]
    elif year < 2008:
        return ["final", "semi-final"]
    else:
        return ["final", "semi-final-1", "semi-final-2"]


def scrape_contest(session, year, rounds, max_attempts=5, delay=0):
    contest = Contest(year)
    for contest_round in rounds:
        for attempt in range(1, max_attempts + 1):
            try:
                contest = scrape_round(
                    session, contest, contest_round, max_attempts, delay
                )
                break
            except Exception as e:
                print(f"[attempt {attempt}/{max_attempts}] Failed {year} {contest_round}: {e}")
                if attempt < max_attempts:
                    time.sleep(5)
        else:
            print(f"[error] Giving up on {year} {contest_round}")

    return contest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eurovision Data Scraper (HTTP)")
    parser.add_argument(
        "--start",
        type=int,
        default=1956,
        help="Start year of the range to scrape",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=datetime.date.today().year,
        help="End year of the range to scrape (inclusive)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0,
        help="Seconds to wait between requests (default: 0)",
    )
    args = parser.parse_args()

    session = requests.Session()

    for year in range(args.start, args.end + 1):
        rounds = get_rounds(year)
        contest = scrape_contest(session, year, rounds, delay=args.delay)
        to_csv(contest)
