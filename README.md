# undervisited-radar

Reads one JSON snapshot of Roblox game records and writes `{"ranked": [ids]}`: the games under
25000 visits judged likeliest to pass 100000 within 30 days, strongest first.

Score per game: `predicted log1p(visits gained in 30 days) - log(100000 - visits)`. The prediction
comes from 1000 boosted trees stored in `model.json` and walked by plain Python in `main.py`
(no imports beyond the standard library, no local modules).

Number of ids: 0, 2, 5 or 10, chosen from the median week-over-week log drift of games with
25000+ visits (below -0.115 dead, below -0.015 quiet, below 0.1 normal, else viral). Extra picks
enlarge the score's denominator and any pick in a dead week scores 0, so the count follows the
number of breakouts each kind of week produces.

    python main.py snapshot.json            # or stdin, or MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    python -I tools/loso.py <kit> loso --fams base,thresh    # needs numpy, scikit-learn

Measured, leave-one-snapshot-out over the 12 practice weeks:
- 22-feature baseline: 0.7269
- baseline + threshold-distance features (shipped): 0.8109
- five other feature families: all worse than the shipped set, see NOTES.md
- local grade: 13 of 13 examples, score 100

The 0.8109 is the best of six candidates on the same folds, so expect less on hidden weeks.
