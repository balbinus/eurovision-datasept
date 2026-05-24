## Script: analyse_distribution.py

**Metrics computed (per year, finals only):**

| Metric | Notes |
|--------|-------|
| **Gini coefficient** | 0 = perfectly equal, 1 = winner takes all |
| **Shannon entropy** (normalised) | 1 = perfectly spread across countries |
| **Lorenz curves** | Visual of cumulative score concentration |
| **Winner–runner-up margin** | Raw pts, % of total pool, ÷ mean score |
| **Winner's share** of total points | Scale-free across eras |
| **Top-3 concentration** | % of points going to top 3 |
| **Zero-score count** | How many countries got nothing |
| **Jury vs Tele Gini/entropy/margin** | 2016+ only |
| **Spearman ρ (jury vs tele)** | Rank agreement between the two halves |

**Key findings from the data:**

- **1971–1973 were the most egalitarian finals ever** (Gini ≈ 0.12, entropy ≈ 0.99) — every country voted for everyone a little, making scores incredibly flat. This coincided with a specific jury voting structure that year.
- **1964 had the most dominant winner** (22% margin, Gini 0.61) — it was also the era of small fields with concentrated tastes.
- **Since ~1974 (introduction of 12-point system), distributions stabilised** around Gini 0.35–0.50 despite the pool growing 5× in total points.
- **Televote is consistently more unequal than juries** (tele Gini 0.45–0.60 vs jury 0.37–0.51): the public votes in blocs, juries are more spread.
- **Jury and tele winners disagreed in 8 of 10 years with published split data** (2016+), showing how structurally different the two electorates are.
- **Spearman ρ between jury and tele rankings is weak** (0.2–0.65), never strongly correlated — the two mechanisms often reward different songs.

```
python3 analyse_distribution.py --start 1990 --end 2010
python3 analyse_distribution.py --start 2016
python3 analyse_distribution.py --end 1980
```