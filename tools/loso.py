"""Leave-one-snapshot-out harness and model exporter (needs numpy + scikit-learn; main.py needs neither).

  python -I tools/loso.py <kit> loso   [--fams base,shape] [--trees 1000 --depth 6 --lr 0.03 --leaf 5]
  python -I tools/loso.py <kit> table  [--base base] [--try shape,life,...]   one LOSO per added family
  python -I tools/loso.py <kit> export [--fams ...]                            writes model.json

The LOSO number is the mean over the 12 practice weeks of the kit's score, each week predicted by a
model fitted on the other 11, with the pick count taken from main.POLICY (never fitted on the folds).
"""
import argparse, glob, importlib.util, json, math, os, sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("radar_main", os.path.join(REPO, "main.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def load(kit):
    snaps = []
    for p in sorted(glob.glob(os.path.join(kit, "examples", "reference", "p*.in"))):
        s = json.load(open(p, encoding="utf-8"))
        r = json.load(open(p[:-3] + ".out", encoding="utf-8"))
        c = M.context(s["games"])
        el = M.eligible(s)
        snaps.append(dict(
            name=os.path.basename(p)[:-3], snap=s, c=c, el=el, ids=[g["id"] for g in el],
            y=np.array([math.log1p(max(0, r["outcomes"][g["id"]] - g["visits"])) for g in el]),
            lv=np.array([math.log(M.THRESH - g["visits"]) for g in el]),
            T=set(r["breakouts"]), k=M.pick_count(M.POLICY, c["drift"])))
    return snaps


def matrix(s, fams):
    return np.array([M.features(g, s["c"], fams) for g in s["el"]])


def kit_score(picks, T):
    if not picks:
        return 1.0 if not T else 0.0
    gain = sum(1 / math.log2(i + 2) for i, p in enumerate(picks) if p in T)
    n = max(len(picks), min(len(T), 10))
    return gain / sum(1 / math.log2(i + 2) for i in range(n))


def fit(X, y, a):
    m = GradientBoostingRegressor(n_estimators=a.trees, max_depth=a.depth, learning_rate=a.lr,
                                  min_samples_leaf=a.leaf, random_state=a.seed)
    return m.fit(X, y)


def fold(h, Xs, snaps, a):
    X = np.vstack([x for i, x in enumerate(Xs) if i != h])
    y = np.concatenate([s["y"] for i, s in enumerate(snaps) if i != h])
    s = snaps[h]
    p = fit(X, y, a).predict(Xs[h])
    order = sorted(zip(p - s["lv"], s["ids"]), key=lambda t: (-t[0], t[1]))
    ids = [i for _, i in order]
    rmse = float(np.sqrt(np.mean((p - s["y"]) ** 2)))
    return kit_score(ids[:s["k"]], s["T"]), rmse


def loso(snaps, fams, a):
    Xs = [matrix(s, fams) for s in snaps]
    res = Parallel(n_jobs=a.jobs)(delayed(fold)(h, Xs, snaps, a) for h in range(len(snaps)))
    sc = [r[0] for r in res]
    return float(np.mean(sc)), sc, float(np.mean([r[1] for r in res])), Xs[0].shape[1]


def line(tag, r, base=None):
    d = "" if base is None else "  delta %+.4f" % (r[0] - base)
    print("%-28s nfeat %3d  LOSO %.4f%s  rmse %.4f  | %s" % (
        tag, r[3], r[0], d, r[2], " ".join("%.3f" % x for x in r[1])), flush=True)


def export(snaps, fams, a):
    X = np.vstack([matrix(s, fams) for s in snaps])
    y = np.concatenate([s["y"] for s in snaps])
    m = fit(X, y, a)
    f, t, r, starts = [], [], [], []
    for est in m.estimators_[:, 0]:
        tr = est.tree_
        base = len(f)
        starts.append(base)
        for n in range(tr.node_count):
            if tr.children_left[n] == -1:
                f.append(-1); t.append(round(float(tr.value[n][0][0]) * a.lr, 4)); r.append(0)
            else:
                assert tr.children_left[n] == n + 1
                f.append(int(tr.feature[n])); t.append(round(float(tr.threshold[n]), 4))
                r.append(base + int(tr.children_right[n]))
    model = {"fams": fams, "policy": M.POLICY, "init": round(float(m.init_.constant_.ravel()[0]), 5),
             "s": starts, "f": f, "t": t, "r": r}
    path = os.path.join(REPO, "model.json")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(model, separators=(",", ":")) + "\n")
    worst = max(abs(M.predict(model, list(x)) - p) for x, p in zip(X, m.predict(X)))
    ins = [kit_score([i for _, i in M.scored(model, s["snap"], s["c"])][:s["k"]], s["T"]) for s in snaps]
    print("wrote %s: %d bytes, %d trees, %d nodes" % (path, os.path.getsize(path), len(starts), len(f)))
    print("max |pure-python - sklearn| prediction gap: %.5f" % worst)
    print("in-sample score (not an estimate): %.4f" % float(np.mean(ins)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kit"); ap.add_argument("mode", choices=["loso", "table", "export"])
    ap.add_argument("--fams", default="base"); ap.add_argument("--base", default="base")
    ap.add_argument("--try", dest="tryf", default="")
    ap.add_argument("--trees", type=int, default=1000); ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.03); ap.add_argument("--leaf", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    snaps = load(a.kit)
    print("weeks:", " ".join("%s:k%d/T%d" % (s["name"], s["k"], len(s["T"])) for s in snaps))
    print("config: trees=%d depth=%d lr=%g leaf=%d seed=%d" % (a.trees, a.depth, a.lr, a.leaf, a.seed))
    if a.mode == "loso":
        line(a.fams, loso(snaps, a.fams.split(","), a))
    elif a.mode == "table":
        base = a.base.split(",")
        b = loso(snaps, base, a)
        line(a.base, b)
        for fam in (a.tryf.split(",") if a.tryf else [k for k in M.FAMILIES if k not in base]):
            line("+" + fam, loso(snaps, base + fam.split("+"), a), b[0])
    else:
        export(snaps, a.fams.split(","), a)


if __name__ == "__main__":
    main()
