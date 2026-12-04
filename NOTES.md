The shipped model is a gradient-boosted regressor (scikit-learn, trees=1000 depth=6 lr=0.03 leaf=5, seed 0) on 28 features: a 22-feature baseline plus the 6-feature `thresh` family (log of visits still needed, current 3-day rate against the rate the threshold needs, days to 100k at the flat rate and at the fitted exponential rate, projected 30-day visits and their ratio to the need). Target is log1p(visits gained in 30 days); ranking score is prediction - log(100000 - visits); pick count is 0/2/5/10 from the median week-over-week log drift of established games (cuts -0.115, -0.015, 0.1). Leave-one-snapshot-out over the 12 practice weeks: 0.8109 (seeds 1 and 2: 0.8106, 0.8094), against 0.7269 for my 22-feature baseline in the same harness (0.7269 on all three seeds). My baseline is not the feature set behind the quoted 0.7947, which I did not have and could not reproduce, so the honest comparison is 0.7269 -> 0.8109 inside this harness, and 0.8109 is 0.016 above the quoted figure. Command: `python -I tools/loso.py <kit> loso --fams base,thresh`; the table below is `python -I tools/loso.py <kit> table` and `... table --base base,thresh`.

Caveats. Only `thresh` is kept: it was chosen as the best of six families on the same 12 folds, so 0.8109 is optimistic by some unknown amount, and the whole gain sits in four weeks (p02, p03, p04, p09) while p07 and p08 got worse. `disp` clears the 0.01 bar alone (+0.0707) but loses 0.0133 on top of `thresh`, so it is not shipped. The pick-count cuts were set by eye on all 12 weeks, not inside the folds; the dead/quiet gap is narrow (-0.084 vs -0.145), and a hidden week on the wrong side scores 0. Capacity was not re-tuned. In-sample score of the shipped model is 0.9306 and is not an estimate. Runtime work is about 0.27 s per case; the local grade flagged wall_budget_over_half, which on this Windows machine is Python start-up (0.4 to 1.1 s for an empty script), not measured in the server image.

| features | n | LOSO | delta | p01 | p02 | p03 | p04 | p05 | p06 | p07 | p08 | p09 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 22 | 0.7269 | | 0.613 | 0.613 | 0.469 | 0.339 | 0.723 | 0.531 | 0.776 | 0.936 | 0.722 |
| base + shape | 31 | 0.6842 | -0.0427 | 0.000 | 0.613 | 0.469 | 0.723 | 0.723 | 0.448 | 0.795 | 0.791 | 0.649 |
| base + life | 28 | 0.7036 | -0.0233 | 0.613 | 0.613 | 0.469 | 0.339 | 0.723 | 0.412 | 0.650 | 0.931 | 0.694 |
| base + disp | 28 | 0.7976 | +0.0707 | 0.387 | 1.000 | 0.765 | 0.616 | 0.723 | 0.586 | 0.795 | 0.927 | 0.773 |
| base + plat | 29 | 0.6956 | -0.0313 | 0.387 | 0.613 | 0.469 | 0.339 | 0.684 | 0.448 | 0.788 | 0.864 | 0.754 |
| base + thresh (shipped) | 28 | 0.8109 | +0.0840 | 0.613 | 1.000 | 0.765 | 0.699 | 0.723 | 0.567 | 0.714 | 0.864 | 0.786 |
| base + rel | 30 | 0.7183 | -0.0087 | 0.000 | 0.613 | 0.765 | 0.509 | 0.699 | 0.586 | 0.731 | 0.870 | 0.845 |
| base + thresh + shape | 37 | 0.7334 | -0.0775 | 0.387 | 0.613 | 0.469 | 0.723 | 0.723 | 0.519 | 0.792 | 0.857 | 0.718 |
| base + thresh + life | 34 | 0.7673 | -0.0437 | 0.613 | 0.613 | 0.765 | 0.553 | 0.723 | 0.673 | 0.650 | 0.848 | 0.768 |
| base + thresh + disp | 34 | 0.7976 | -0.0133 | 0.613 | 1.000 | 0.765 | 0.655 | 0.723 | 0.586 | 0.647 | 0.864 | 0.718 |
| base + thresh + plat | 35 | 0.7632 | -0.0477 | 0.613 | 0.613 | 0.765 | 0.699 | 0.699 | 0.412 | 0.710 | 0.860 | 0.785 |
| base + thresh + rel | 36 | 0.7775 | -0.0334 | 0.613 | 0.613 | 0.765 | 0.553 | 0.723 | 0.567 | 0.716 | 0.931 | 0.849 |

Deltas in the last five rows are against base + thresh. p10, p11, p12 (nothing broke out) score 1.000 in every row. Families: shape = up-run, share of up-days, half-to-half acceleration, new-high flags, exponential vs linear rate; life = window share of lifetime, pre-window rate, current rate against lifetime rate; disp = MAD of logged counts, max day against second max and median, top-day share; plat = share of snapshot visits and in-snapshot ranks on four columns; rel = growth net of platform drift, quality against the snapshot median.

Re-check 2026-12-05, local grade (`node cli/makefun.mjs grade-local --kit . --bot <repo> --driver process --commit b33f6a5`): scores {"passed":1,"score":100,"tests_passed":13,"tests_total":13}, 100 of 100 points over 13 checks, flag wall_budget_over_half.
Re-check 2026-12-05, LOSO (`python -I -B tools/loso.py <kit> loso --fams base,thresh`, trees=1000 depth=6 lr=0.03 leaf=5 seed=0): nfeat 28, LOSO 0.8109, rmse 0.5881.
