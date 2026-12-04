"""Undervisited radar: rank eligible games by predicted 30-day gain against the 100k threshold.

Single module on purpose: the grader runs `python3.13 -P -s main.py`, so nothing local can be imported.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
THRESH = 100000
ELIG = 25000
NDAYS = 14
POLICY = {"dead": -0.115, "quiet": -0.015, "viral": 0.1, "k": [0, 2, 5, 10]}


def med(v):
    v = sorted(v)
    n = len(v)
    if not n:
        return 0.0
    return float(v[n // 2]) if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def series(g):
    d = [max(0, int(x)) for x in (g.get("daily_visits") or [])][-NDAYS:]
    return [0] * (NDAYS - len(d)) + d


def context(games):
    """Snapshot-level numbers. drift = median log(recent week / prior week) over established games."""
    r7, r3 = [], []
    for g in games:
        if g["visits"] >= ELIG:
            d = series(g)
            r7.append(math.log((sum(d[7:]) + 5.0) / (sum(d[:7]) + 5.0)))
            r3.append(math.log((sum(d[-3:]) + 3.0) / (sum(d[:3]) + 3.0)))
    el = [g for g in games if g["visits"] < ELIG]
    ds = [series(g) for g in el]
    return {
        "drift": med(r7), "drift3": med(r3),
        "tot_w": sum(sum(series(g)) for g in games),
        "tot_l3": sum(sum(series(g)[-3:]) for g in games),
        "el_l3": sum(sum(d[-3:]) for d in ds),
        "fr_med": med([g.get("favorites", 0) / (g["visits"] + 1.0) for g in el]),
        "sess_med": med([float(g.get("avg_session_min", 0) or 0) for g in el]),
        "cols": {
            "l3": sorted(sum(d[-3:]) for d in ds),
            "gr": sorted(math.log((sum(d[7:]) + 3.0) / (sum(d[:7]) + 3.0)) for d in ds),
            "v": sorted(g["visits"] for g in el),
            "er": sorted(exp_rate(d) for d in ds),
        },
    }


def fam_base(g, c):
    d = series(g)
    v = g["visits"]
    fav = g.get("favorites", 0)
    sess = float(g.get("avg_session_min", 0) or 0)
    age = max(1, int(g.get("days_since_release", 1) or 1))
    a7, b7 = sum(d[7:]), sum(d[:7])
    l3, f3 = sum(d[-3:]), sum(d[:3])
    act = [i for i, x in enumerate(d) if x > 0]
    active = NDAYS - act[0] if act else 0
    mx = max(d)
    fr = fav / (v + 1.0)
    return [
        math.log1p(v), math.log1p(fav), fr, sess, math.log1p(age),
        math.log1p(a7), math.log1p(b7), math.log((a7 + 3.0) / (b7 + 3.0)),
        math.log((l3 + 2.0) / (f3 + 2.0)), math.log1p(d[-1]), math.log1p(mx),
        d[-1] / (mx + 1.0), float(active), float(NDAYS - len(act)),
        math.log1p(v / float(age)),
        math.log((d[-1] + d[-2] + 2.0) / (d[-7] + d[-8] + 2.0)),
        math.log1p(med(d[-5:])), math.log1p(sum(d) / float(NDAYS)),
        fr * sess, math.log1p(l3 / 3.0),
        c["drift"], c["drift3"],
    ]


def live(d):
    """The series from the first non-zero day on (at least the last day)."""
    for i, x in enumerate(d):
        if x > 0:
            return d[i:]
    return d[-1:]


def slope(y):
    n = len(y)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2.0, sum(y) / float(n)
    return sum((i - mx) * (v - my) for i, v in enumerate(y)) / sum((i - mx) ** 2 for i in range(n))


def exp_rate(d):
    """Daily growth rate of the live series, fitted on log counts."""
    return slope([math.log(x + 1.0) for x in live(d)])


def fam_shape(g, c):
    """Shape of the daily series: runs, up-days, acceleration, new highs, exponential vs linear."""
    d = series(g)
    a = live(d)
    n = len(a)
    ups = sum(1 for i in range(1, n) if a[i] > a[i - 1])
    run = 0
    for i in range(n - 1, 0, -1):
        if a[i] > a[i - 1]:
            run += 1
        else:
            break
    la = [math.log(x + 1.0) for x in a]
    h = n // 2
    acc = slope(la[h:]) - slope(la[:n - h]) if n >= 4 else 0.0
    prev = max(a[:-2]) if n > 2 else 0
    mean = sum(a) / float(n)
    lin = slope(a) / (mean + 1.0)
    er = slope(la)
    # residual of the log fit: how well a pure exponential describes the series
    my = sum(la) / float(n)
    res = math.sqrt(sum((v - my - er * (i - (n - 1) / 2.0)) ** 2 for i, v in enumerate(la)) / n)
    return [
        float(run), ups / float(max(1, n - 1)), acc,
        float(min(a[-1], a[-2]) > prev) if n > 2 else 0.0,
        math.log((a[-1] + 1.0) / (prev + 1.0)), er, lin, er - lin, res,
    ]


def fam_life(g, c):
    """Lifetime against the 14-day window."""
    d = series(g)
    v = g["visits"]
    age = max(1, int(g.get("days_since_release", 1) or 1))
    w = sum(d)
    pre = max(0, v - w)
    pre_days = max(0, age - NDAYS)
    cur = sum(d[-3:]) / 3.0
    return [
        w / (v + 1.0), math.log1p(pre), math.log1p(pre / (pre_days + 1.0)),
        math.log((cur + 1.0) / (v / float(age) + 1.0)),
        math.log((cur + 1.0) / (pre / (pre_days + 1.0) + 1.0)),
        float(min(age, NDAYS)),
    ]


def fam_disp(g, c):
    """Dispersion: is the window carried by one day."""
    d = series(g)
    a = live(d)
    n = len(a)
    la = sorted(math.log(x + 1.0) for x in a)
    m = med(la)
    mad = sum(abs(x - m) for x in la) / n
    s = sorted(a, reverse=True)
    second = s[1] if n > 1 else 0
    tot = sum(a)
    dif = [abs(math.log((a[i] + 1.0) / (a[i - 1] + 1.0))) for i in range(1, n)]
    return [
        mad, math.log((s[0] + 1.0) / (second + 1.0)), s[0] / (tot + 1.0),
        float(NDAYS - 1 - d.index(max(d))), sum(dif) / float(max(1, len(dif))),
        math.log((s[0] + 1.0) / (med(a) + 1.0)),
    ]


def fam_plat(g, c):
    """Concentration: the game's share of the snapshot and its rank inside it."""
    d = series(g)
    w, l3, v = sum(d), sum(d[-3:]), g["visits"]
    gr = math.log((sum(d[7:]) + 3.0) / (sum(d[:7]) + 3.0))

    def rank(key, val):
        col = c["cols"][key]
        lo, hi = 0, len(col)
        while lo < hi:
            mid = (lo + hi) // 2
            if col[mid] < val:
                lo = mid + 1
            else:
                hi = mid
        return lo / float(max(1, len(col)))

    return [
        math.log((w + 1.0) / (c["tot_w"] + 1.0)), math.log((l3 + 1.0) / (c["tot_l3"] + 1.0)),
        math.log((l3 + 1.0) / (c["el_l3"] + 1.0)),
        rank("l3", l3), rank("gr", gr), rank("v", v), rank("er", exp_rate(d)),
    ]


def fam_thresh(g, c):
    """Distance to the threshold: needed rate, days to 100k at the flat and at the fitted rate."""
    d = series(g)
    v = g["visits"]
    need = float(THRESH - v)
    cur = (d[-1] + d[-2] + d[-3]) / 3.0
    er = max(-0.5, min(0.5, exp_rate(d)))
    flat = need / (cur + 1.0)
    # days until the cumulative visits of cur*exp(er*t) reach the threshold, capped at 120
    days, tot, x = 120, 0.0, cur
    for t in range(1, 121):
        x *= math.exp(er)
        tot += x
        if tot >= need:
            days = t
            break
    proj, x = 0.0, cur
    for t in range(30):
        x *= math.exp(er)
        proj += x
    return [
        math.log(need), math.log((cur + 1.0) / (need / 30.0)), math.log1p(min(flat, 3000.0)),
        float(days), math.log1p(proj), math.log((proj + 1.0) / need),
    ]


def fam_rel(g, c):
    """Growth and quality read against the week: growth net of platform drift, favorites per recent visit."""
    d = series(g)
    v = g["visits"]
    fav = g.get("favorites", 0)
    sess = float(g.get("avg_session_min", 0) or 0)
    gr = math.log((sum(d[7:]) + 3.0) / (sum(d[:7]) + 3.0))
    er = exp_rate(d)
    fr = fav / (v + 1.0)
    return [
        gr - c["drift"], er - c["drift"] / 7.0, er * 30.0 + c["drift"] * 4.0,
        math.log1p(sess) + math.log(fr + 0.005), fr - c["fr_med"], sess - c["sess_med"],
        er * math.log1p(sess), er * fr * 100.0,
    ]


FAMILIES = {"base": fam_base, "shape": fam_shape, "life": fam_life, "disp": fam_disp,
            "plat": fam_plat, "thresh": fam_thresh, "rel": fam_rel}


def features(g, c, fams):
    x = []
    for f in fams:
        x.extend(FAMILIES[f](g, c))
    return [round(t, 3) for t in x]


def eligible(snap):
    return [g for g in snap["games"] if g["visits"] < ELIG]


def predict(model, x):
    """Flat preorder trees: f = feature (-1 leaf), t = threshold or leaf value, r = right child."""
    f, t, r = model["f"], model["t"], model["r"]
    s = model["init"]
    for n in model["s"]:
        while f[n] >= 0:
            n = n + 1 if x[f[n]] <= t[n] else r[n]
        s += t[n]
    return s


def scored(model, snap, c):
    fams = model.get("fams", ["base"])
    out = []
    for g in eligible(snap):
        p = predict(model, features(g, c, fams))
        out.append((p - math.log(THRESH - g["visits"]), g["id"]))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def pick_count(policy, drift):
    if drift < policy["dead"]:
        return policy["k"][0]
    if drift < policy["quiet"]:
        return policy["k"][1]
    if drift < policy["viral"]:
        return policy["k"][2]
    return policy["k"][3]


def solve(snap, model):
    c = context(snap["games"])
    k = pick_count(model.get("policy", POLICY), c["drift"])
    if model.get("s"):
        order = scored(model, snap, c)
    else:
        order = sorted(((-sum(series(g)[7:]), g["id"]) for g in eligible(snap)))
    out = []
    for _, i in order:
        if i not in out:
            out.append(i)
    return out[:min(k, 10)]


def main():
    args = sys.argv[1:]
    ind = os.environ.get("MAKEFUN_INPUT_DIR")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR")
    jobs = []
    if args:
        jobs.append((args[0], None))
    elif ind and os.path.isdir(ind):
        for fn in sorted(os.listdir(ind)):
            if fn.endswith(".in"):
                jobs.append((os.path.join(ind, fn), os.path.join(outd or ".", fn[:-3] + ".out")))
    else:
        jobs.append((None, None))
    try:
        with open(os.path.join(HERE, "model.json"), encoding="utf-8") as fh:
            model = json.load(fh)
    except Exception:
        model = {}
    for src, dst in jobs:
        try:
            if src is None:
                raw = sys.stdin.buffer.read()
            else:
                with open(src, "rb") as fh:
                    raw = fh.read()
            ranked = solve(json.loads(raw.decode("utf-8-sig")), model)
        except Exception:
            ranked = []
        text = json.dumps({"ranked": ranked})
        if dst:
            with open(dst, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            print(text)


if __name__ == "__main__":
    main()
