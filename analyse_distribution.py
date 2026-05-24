#!/usr/bin/env python3
"""
Eurovision Finals — Vote Distribution & Competition Analysis
============================================================
Computes year-over-year metrics for Eurovision finals:

  • Gini coefficient (total, jury, tele where available – 2016+)
  • Normalised Shannon entropy (higher = more spread, lower = winner-takes-all)
  • Lorenz curves for selected years
  • Winner–runner-up margin (raw, % of total points, mean-normalised)
  • Top-3 share of total points
  • Zero-score count
  • Jury–tele Spearman rank correlation (2016+)

Normalisation note
------------------
The total number of points awarded varies by year because the number of
participating/voting countries has grown over time (more voters → more points
in the pool).  All distribution metrics (Gini, entropy, concentration) are
inherently scale-free.  For margins we report both raw values and values
divided by total_points so years are comparable.
"""

import argparse
import csv
import sys
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

# ── Metric helpers ─────────────────────────────────────────────────────────────

def gini(scores: list[float]) -> float:
    """Gini coefficient for a list of non-negative values (0 = equality, 1 = all to one)."""
    arr = np.sort(np.array(scores, dtype=float))
    n = len(arr)
    total = arr.sum()
    if n == 0 or total == 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((2 * (idx * arr).sum() / (n * total)) - (n + 1) / n)


def entropy_norm(scores: list[float]) -> float:
    """Shannon entropy normalised by log2(n) → in [0, 1]."""
    arr = np.array(scores, dtype=float)
    total = arr.sum()
    n = len(arr)
    if total == 0 or n < 2:
        return float("nan")
    probs = arr / total
    probs = probs[probs > 0]
    raw = -float(np.dot(probs, np.log2(probs)))
    return raw / np.log2(n)


def lorenz_curve(scores: list[float]):
    """Return (cum_population_share, cum_score_share) for a Lorenz curve."""
    arr = np.sort(np.array(scores, dtype=float))
    cum = np.concatenate([[0.0], np.cumsum(arr)])
    pop = np.linspace(0.0, 1.0, len(arr) + 1)
    return pop, cum / cum[-1]


# ── Data loading ───────────────────────────────────────────────────────────────

def load_finals() -> dict[int, list[dict]]:
    """
    Returns {year: [contestant_dict, ...]} for finalists only.
    Skips years with no valid point data.
    jury/tele are set to None when the split is not published (pre-2016).
    """
    data: dict[int, list[dict]] = defaultdict(list)
    with open("contestants.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pf = row["place_final"].strip()
            pts_str = row["points_final"].strip()
            if not pf or not pts_str:
                continue
            try:
                place = float(pf)
                pts = float(pts_str)
            except ValueError:
                continue
            if place < 1:
                continue

            year = int(row["year"])

            def _opt(key):
                v = row[key].strip()
                return float(v) if v else None

            data[year].append(
                {
                    "country": row["to_country"],
                    "place": place,
                    "points": pts,
                    "jury": _opt("points_jury_final"),
                    "tele": _opt("points_tele_final"),
                }
            )
    return data


def has_jury_tele_split(rows: list[dict]) -> bool:
    """
    True when the year has real jury + tele published data.
    Detection: at least one country has a non-zero jury value AND
    sum(jury) + sum(tele) ≈ sum(total).
    """
    sum_j = sum(r["jury"] or 0.0 for r in rows)
    sum_t = sum(r["tele"] or 0.0 for r in rows)
    sum_tot = sum(r["points"] for r in rows)
    return sum_tot > 0 and abs((sum_j + sum_t) - sum_tot) / sum_tot < 0.05


# ── Per-year metrics ───────────────────────────────────────────────────────────

def compute_metrics(data: dict[int, list[dict]]) -> list[dict]:
    results = []
    for year in sorted(data):
        rows = data[year]
        pts = sorted([r["points"] for r in rows], reverse=True)
        n = len(pts)
        if n < 2:
            continue  # 1956 has no full score table

        total = float(sum(pts))
        mean_pts = total / n

        # ── Distribution ──────────────────────────────────────────────────────
        g_total = gini(pts)
        h_total = entropy_norm(pts)
        top3_share = sum(pts[:3]) / total * 100 if total else float("nan")
        zero_count = sum(1 for p in pts if p == 0)

        # ── Winner–runner-up margin ───────────────────────────────────────────
        winner_pts, runner_pts = pts[0], pts[1]
        raw_margin = winner_pts - runner_pts
        pct_margin = raw_margin / total * 100          # % of all points in pool
        mean_norm_margin = raw_margin / mean_pts       # in units of "average score"
        winner_share = winner_pts / total * 100

        # ── Jury / tele split ─────────────────────────────────────────────────
        split = has_jury_tele_split(rows)
        if split:
            jury_pts = sorted([r["jury"] or 0.0 for r in rows], reverse=True)
            tele_pts = sorted([r["tele"] or 0.0 for r in rows], reverse=True)

            g_jury = gini(jury_pts)
            g_tele = gini(tele_pts)
            h_jury = entropy_norm(jury_pts)
            h_tele = entropy_norm(tele_pts)

            # Rank correlation between jury and tele (all countries)
            jrank = [r["jury"] or 0.0 for r in rows]
            trank = [r["tele"] or 0.0 for r in rows]
            rho, _ = spearmanr(jrank, trank)

            # Winner margin by source
            j_margin = jury_pts[0] - jury_pts[1] if len(jury_pts) >= 2 else float("nan")
            t_margin = tele_pts[0] - tele_pts[1] if len(tele_pts) >= 2 else float("nan")
            j_margin_pct = j_margin / sum(jury_pts) * 100 if sum(jury_pts) else float("nan")
            t_margin_pct = t_margin / sum(tele_pts) * 100 if sum(tele_pts) else float("nan")

            # Who won jury vs who won tele?
            jury_winner = max(rows, key=lambda r: r["jury"] or 0.0)["country"]
            tele_winner = max(rows, key=lambda r: r["tele"] or 0.0)["country"]
            jury_tele_agree = jury_winner == tele_winner
        else:
            g_jury = g_tele = h_jury = h_tele = float("nan")
            rho = float("nan")
            j_margin = t_margin = j_margin_pct = t_margin_pct = float("nan")
            jury_winner = tele_winner = None
            jury_tele_agree = None

        results.append(
            {
                "year": year,
                "n": n,
                "total_points": total,
                "mean_pts": mean_pts,
                "winner_pts": winner_pts,
                "runner_pts": runner_pts,
                "winner_share_pct": winner_share,
                "raw_margin": raw_margin,
                "pct_margin": pct_margin,
                "mean_norm_margin": mean_norm_margin,
                "gini_total": g_total,
                "entropy_total": h_total,
                "top3_share": top3_share,
                "zero_count": zero_count,
                "has_split": split,
                "gini_jury": g_jury,
                "gini_tele": g_tele,
                "entropy_jury": h_jury,
                "entropy_tele": h_tele,
                "jury_tele_rho": rho,
                "j_margin": j_margin,
                "t_margin": t_margin,
                "j_margin_pct": j_margin_pct,
                "t_margin_pct": t_margin_pct,
                "jury_winner": jury_winner,
                "tele_winner": tele_winner,
                "jury_tele_agree": jury_tele_agree,
            }
        )
    return results


# ── Printing ───────────────────────────────────────────────────────────────────

DASH = "─"

def print_table(metrics: list[dict]) -> None:
    header = (
        f"{'Year':>4}  {'N':>2}  {'TotalPts':>8}  {'Gini':>5}  {'Entropy':>7}  "
        f"{'Top3%':>6}  {'0s':>2}  {'Margin%':>7}  {'MeanNorm':>8}"
    )
    print(header)
    print(DASH * len(header))
    for m in metrics:
        print(
            f"{m['year']:>4}  {m['n']:>2}  {m['total_points']:>8.0f}  "
            f"{m['gini_total']:>5.3f}  {m['entropy_total']:>7.4f}  "
            f"{m['top3_share']:>6.1f}  {m['zero_count']:>2}  "
            f"{m['pct_margin']:>7.2f}  {m['mean_norm_margin']:>8.3f}"
        )

    print()
    # Split table (2016+)
    split_rows = [m for m in metrics if m["has_split"]]
    if split_rows:
        print("Jury / Televote split (2016+)")
        hdr2 = (
            f"{'Year':>4}  {'GiniJ':>5}  {'GiniT':>5}  {'HJ':>6}  {'HT':>6}  "
            f"{'J-T Rho':>7}  {'MarginJ%':>8}  {'MarginT%':>8}  {'Agree':>5}"
        )
        print(hdr2)
        print(DASH * len(hdr2))
        for m in split_rows:
            agree_str = "yes" if m["jury_tele_agree"] else "NO"
            print(
                f"{m['year']:>4}  {m['gini_jury']:>5.3f}  {m['gini_tele']:>5.3f}  "
                f"{m['entropy_jury']:>6.4f}  {m['entropy_tele']:>6.4f}  "
                f"{m['jury_tele_rho']:>7.3f}  {m['j_margin_pct']:>8.2f}  "
                f"{m['t_margin_pct']:>8.2f}  {agree_str:>5}"
            )


# ── Plotting ───────────────────────────────────────────────────────────────────

SPLIT_START = 2016  # first year with published jury+tele breakdown in finals

# Colours
C_TOTAL = "#2b6cb0"
C_JURY  = "#d97706"
C_TELE  = "#059669"


def _arr(metrics, key, only_split=False):
    rows = [m for m in metrics if (not only_split or m["has_split"])]
    years = [m["year"] for m in rows]
    vals  = [m[key] for m in rows]
    return np.array(years), np.array(vals, dtype=float)


def plot_overview(metrics: list[dict]) -> plt.Figure:
    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    fig.suptitle("Eurovision Finals — Vote Distribution Metrics (year-over-year)", fontsize=14, y=0.98)

    years_all = np.array([m["year"] for m in metrics])

    # ── Gini ─────────────────────────────────────────────────────────────────
    ax = axes[0, 0]
    yg, gg = _arr(metrics, "gini_total")
    ax.plot(yg, gg, "o-", color=C_TOTAL, ms=3, lw=1.5, label="Total")
    yj, gj = _arr(metrics, "gini_jury", only_split=True)
    yt, gt = _arr(metrics, "gini_tele", only_split=True)
    ax.plot(yj, gj, "s--", color=C_JURY, ms=4, lw=1.2, label="Jury (2016+)")
    ax.plot(yt, gt, "^--", color=C_TELE, ms=4, lw=1.2, label="Tele (2016+)")
    ax.set_title("Gini Coefficient  (0 = equal, 1 = winner takes all)")
    ax.set_ylabel("Gini")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # ── Shannon entropy ───────────────────────────────────────────────────────
    ax = axes[0, 1]
    yh, hh = _arr(metrics, "entropy_total")
    ax.plot(yh, hh, "o-", color=C_TOTAL, ms=3, lw=1.5, label="Total")
    yhj, hhj = _arr(metrics, "entropy_jury", only_split=True)
    yht, hht = _arr(metrics, "entropy_tele", only_split=True)
    ax.plot(yhj, hhj, "s--", color=C_JURY, ms=4, lw=1.2, label="Jury (2016+)")
    ax.plot(yht, hht, "^--", color=C_TELE, ms=4, lw=1.2, label="Tele (2016+)")
    ax.set_title("Shannon Entropy (normalised)  (1 = perfectly spread)")
    ax.set_ylabel("H / H_max")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    # ── Winner–runner-up margin ───────────────────────────────────────────────
    ax = axes[1, 0]
    ym, pm = _arr(metrics, "pct_margin")
    ax.bar(ym, pm, color=C_TOTAL, alpha=0.7, width=0.8, label="Total")
    yj2, pj2 = _arr(metrics, "j_margin_pct", only_split=True)
    yt2, pt2 = _arr(metrics, "t_margin_pct", only_split=True)
    ax.plot(yj2, pj2, "s", color=C_JURY, ms=5, label="Jury (2016+)", zorder=3)
    ax.plot(yt2, pt2, "^", color=C_TELE, ms=5, label="Tele (2016+)", zorder=3)
    ax.set_title("Winner – Runner-up Margin  (% of total points pool)")
    ax.set_ylabel("Margin / Σ points  [%]")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    # ── Mean-normalised margin ────────────────────────────────────────────────
    ax = axes[1, 1]
    ynm, nm = _arr(metrics, "mean_norm_margin")
    ax.plot(ynm, nm, "o-", color="#7c3aed", ms=3, lw=1.5)
    ax.set_title("Winner – Runner-up Margin  (÷ mean finalist score)")
    ax.set_ylabel("Margin / mean points")
    ax.grid(True, alpha=0.3)
    ax.axhline(1, color="gray", lw=0.8, ls="--", label="= 1 mean score")
    ax.legend(fontsize=8)

    # ── Top-3 concentration ───────────────────────────────────────────────────
    ax = axes[2, 0]
    yc, tc = _arr(metrics, "top3_share")
    ax.plot(yc, tc, "o-", color="#dc2626", ms=3, lw=1.5)
    ax.set_title("Top-3 Share of Total Points  [%]")
    ax.set_ylabel("% of total points")
    ax.grid(True, alpha=0.3)

    # ── Context: finalists & points ───────────────────────────────────────────
    ax = axes[2, 1]
    yn, nn = _arr(metrics, "n")
    yp, tp = _arr(metrics, "total_points")
    color_n = "#1d4ed8"
    color_p = "#b45309"
    ax2 = ax.twinx()
    ax.bar(yn, nn, color=color_n, alpha=0.4, width=0.8, label="# finalists")
    ax2.plot(yp, tp, "o-", color=color_p, ms=3, lw=1.5, label="Total points")
    ax.set_ylabel("# finalists", color=color_n)
    ax2.set_ylabel("Total points awarded", color=color_p)
    ax.set_title("Contest Size Over Time")
    handles = [
        Line2D([0], [0], color=color_n, lw=6, alpha=0.4, label="# finalists"),
        Line2D([0], [0], color=color_p, marker="o", ms=4, lw=1.5, label="Total points"),
    ]
    ax.legend(handles=handles, fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    for ax in axes.flat:
        ax.set_xlabel("Year")
        ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    return fig


def plot_lorenz(data: dict[int, list[dict]]) -> plt.Figure:
    """Lorenz curves for a selection of years."""
    all_years = sorted(data)
    # Pick ~10 evenly-spaced years plus the two most recent
    milestones = list(range(1957, 1990, 6)) + list(range(1990, 2016, 5)) + [2016, 2019, 2023, 2026]
    # Clamp to available years
    selected = sorted({min(all_years, key=lambda y: abs(y - t)) for t in milestones})
    # Avoid duplicates
    seen = set()
    selected = [y for y in selected if not (y in seen or seen.add(y))]

    n_curves = len(selected)
    cmap = plt.get_cmap("plasma", n_curves)

    fig, ax = plt.subplots(figsize=(9, 7))
    # Perfect-equality line
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect equality")

    for i, year in enumerate(selected):
        rows = data.get(year, [])
        pts = [r["points"] for r in rows if r["points"] is not None]
        if len(pts) < 2:
            continue
        pop, score = lorenz_curve(pts)
        ax.plot(pop, score, color=cmap(i), lw=1.6, label=str(year))

    ax.set_xlabel("Cumulative share of finalists (ranked lowest → highest score)")
    ax.set_ylabel("Cumulative share of total points")
    ax.set_title("Lorenz Curves — Eurovision Finals\n"
                 "(further below diagonal = more concentrated / unequal)")
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_jury_tele(metrics: list[dict], data: dict[int, list[dict]]) -> plt.Figure:
    """Three panels for the jury-vs-tele era (2016+)."""
    split = [m for m in metrics if m["has_split"]]
    if not split:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Jury vs Televote Split — Eurovision Finals (2016+)", fontsize=13)

    years = np.array([m["year"] for m in split])

    # ── Gini comparison ───────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(years, [m["gini_jury"] for m in split], "s-", color=C_JURY, ms=5, lw=1.4, label="Jury")
    ax.plot(years, [m["gini_tele"] for m in split], "^-", color=C_TELE, ms=5, lw=1.4, label="Tele")
    ax.plot(years, [m["gini_total"] for m in split], "o--", color=C_TOTAL, ms=4, lw=1.0, alpha=0.7, label="Total")
    ax.set_title("Gini Coefficient")
    ax.set_ylabel("Gini")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Winner margin comparison ───────────────────────────────────────────────
    ax = axes[1]
    ax.bar(years - 0.25, [m["j_margin_pct"] for m in split], 0.45, color=C_JURY, alpha=0.8, label="Jury")
    ax.bar(years + 0.25, [m["t_margin_pct"] for m in split], 0.45, color=C_TELE, alpha=0.8, label="Tele")
    ax.set_title("Winner–Runner-up Margin\n(% of respective points pool)")
    ax.set_ylabel("Margin [%]")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    # Annotate disagreements
    for m in split:
        if not m["jury_tele_agree"]:
            ax.annotate("≠", xy=(m["year"], max(m["j_margin_pct"], m["t_margin_pct"]) + 0.3),
                        ha="center", fontsize=9, color="red", fontweight="bold")

    # ── Rank correlation ───────────────────────────────────────────────────────
    ax = axes[2]
    rhos = [m["jury_tele_rho"] for m in split]
    colors = [C_JURY if r > 0 else "#ef4444" for r in rhos]
    ax.bar(years, rhos, color=colors, alpha=0.85)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(0.7, color="gray", lw=0.8, ls="--", label="ρ = 0.7 threshold")
    ax.set_title("Jury–Tele Rank Correlation\n(Spearman ρ on received points)")
    ax.set_ylabel("Spearman ρ")
    ax.set_ylim(-1, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    # Annotate ≠ winner years
    for m in split:
        if not m["jury_tele_agree"]:
            ax.annotate(f"{m['year']}", xy=(m["year"], m["jury_tele_rho"] - 0.06),
                        ha="center", fontsize=7, color="#dc2626", rotation=45)

    for ax in axes:
        ax.set_xlabel("Year")
        ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    return fig


def plot_winner_anatomy(metrics: list[dict], data: dict[int, list[dict]]) -> plt.Figure:
    """
    Two-panel figure:
    Left  – Winner's share of total points over time.
    Right – Score of winner, runner-up, and last place (as % of total points),
            stacked context showing how far apart top and bottom are.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Winner's Dominance & Score Spread — Eurovision Finals", fontsize=13)

    years = np.array([m["year"] for m in metrics])

    # ── Winner share ─────────────────────────────────────────────────────────
    ax = axes[0]
    ws = np.array([m["winner_share_pct"] for m in metrics])
    ax.fill_between(years, ws, alpha=0.25, color=C_TOTAL)
    ax.plot(years, ws, "o-", color=C_TOTAL, ms=3, lw=1.5)
    # Annotate notable outliers
    top5 = sorted(metrics, key=lambda m: m["winner_share_pct"], reverse=True)[:5]
    for m in top5:
        ax.annotate(
            f"{m['year']}",
            xy=(m["year"], m["winner_share_pct"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color="#dc2626",
        )
    ax.set_title("Winner's Share of Total Points [%]")
    ax.set_ylabel("Winner points / Σ all points  [%]")
    ax.set_xlabel("Year")
    ax.grid(True, alpha=0.3)

    # ── Score percentile bands ───────────────────────────────────────────────
    ax = axes[1]
    for m in metrics:
        rows = data[m["year"]]
        pts = sorted([r["points"] for r in rows], reverse=True)
        t = sum(pts)
        if t == 0:
            continue
        # Plot thin vertical line from last-place share to winner share
        x = m["year"]
        bottom = min(pts) / t * 100
        top = max(pts) / t * 100
        median_v = float(np.median(pts)) / t * 100
        ax.plot([x, x], [bottom, top], color="gray", lw=0.5, alpha=0.5)
        ax.scatter([x], [top], color=C_TOTAL, s=8, zorder=3)
        ax.scatter([x], [median_v], color="#9ca3af", s=5, zorder=3, marker="_")
        ax.scatter([x], [bottom], color="#ef4444", s=6, zorder=3)

    # Legend
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TOTAL, ms=6, label="Winner"),
        Line2D([0], [0], marker="_", color="#9ca3af", ms=8, lw=1.5, label="Median"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ef4444", ms=6, label="Last place"),
    ]
    ax.legend(handles=handles, fontsize=8)
    ax.set_title("Score Distribution Range per Year\n(as % of total points pool)")
    ax.set_ylabel("Score / Σ all points  [%]")
    ax.set_xlabel("Year")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Eurovision finals vote-distribution analysis.")
    parser.add_argument("--start", type=int, default=None, metavar="YEAR",
                        help="First year to include (inclusive).")
    parser.add_argument("--end",   type=int, default=None, metavar="YEAR",
                        help="Last year to include (inclusive).")
    args = parser.parse_args()

    print("Loading contestants.csv …")
    data = load_finals()

    # ── Year filtering ────────────────────────────────────────────────────────
    if args.start is not None:
        data = {y: v for y, v in data.items() if y >= args.start}
    if args.end is not None:
        data = {y: v for y, v in data.items() if y <= args.end}

    if not data:
        sys.exit("No data in the specified year range.")

    print(f"  → {sum(len(v) for v in data.values())} finalist rows across {len(data)} years"
          f" ({min(data)}–{max(data)}).\n")

    print("Computing metrics …")
    metrics = compute_metrics(data)

    # ── Console report ────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("EUROVISION FINALS — VOTE DISTRIBUTION SUMMARY")
    print("=" * 80)
    print()
    print_table(metrics)

    # ── Extremes ──────────────────────────────────────────────────────────────
    def best(key, label, reverse=True, fmt=".3f"):
        top = sorted(metrics, key=lambda m: m[key] if not np.isnan(m[key]) else (-9e9 if reverse else 9e9),
                     reverse=reverse)[:5]
        print(f"\nTop-5 years by {label}:")
        for m in top:
            v = m[key]
            print(f"  {m['year']}  {label}={v:{fmt}}  (n={m['n']}, total={m['total_points']:.0f})")

    best("gini_total",         "Gini (total)",          reverse=True,  fmt=".4f")
    best("gini_total",         "Gini (total)",          reverse=False, fmt=".4f")
    best("pct_margin",         "Margin% (total)",       reverse=True,  fmt=".2f")
    best("mean_norm_margin",   "Margin/mean (total)",   reverse=True,  fmt=".3f")
    best("top3_share",         "Top-3 share%",          reverse=True,  fmt=".1f")
    best("entropy_total",      "Entropy (total)",       reverse=True,  fmt=".4f")

    split = [m for m in metrics if m["has_split"]]
    if split:
        disagree = [m for m in split if not m["jury_tele_agree"]]
        print(f"\nYears where jury winner ≠ tele winner: {[m['year'] for m in disagree]}")
        for m in disagree:
            print(f"  {m['year']}: jury→{m['jury_winner']}  tele→{m['tele_winner']}  "
                  f"overall winner based on total points")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots …")
    figs = []
    figs.append(("overview", plot_overview(metrics)))
    figs.append(("lorenz",   plot_lorenz(data)))
    jt_fig = plot_jury_tele(metrics, data)
    if jt_fig:
        figs.append(("jury_tele", jt_fig))
    figs.append(("winner_anatomy", plot_winner_anatomy(metrics, data)))

    for name, fig in figs:
        path = f"plot_{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved {path}")

    plt.show()
    print("\nDone.")


if __name__ == "__main__":
    main()
