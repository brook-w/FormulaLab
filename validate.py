from formulas import *
import hashlib

raw = ROOT / "data/airfoil_self_noise.dat"
assert (
    hashlib.sha256(raw.read_bytes()).hexdigest()
    == "74c75fd71783f1e6b71f8a622b993dc592897a97cd689c5090a07147a1b097b3"
)
cols = ["freq", "angle", "chord", "speed", "thick"]
a = np.loadtxt(raw)
X, y = a[:, :-1], a[:, -1]
_, g = np.unique(X[:, 1:], axis=0, return_inverse=True)
assert len(y) == 1503 and len(set(g)) == 106
table = pd.DataFrame(X, columns=cols).assign(group=g, db=y)
table.to_csv(ROOT / "data/airfoil.csv", index=False)
cases = {}
scored = []


def run(title, test):
    info, pred = compare(X, y, cols, g, test)
    cases[title] = info
    scored.append(
        pd.DataFrame(pred).assign(
            split=title, row=np.where(test)[0], group=g[test], actual=y[test]
        )
    )
    print(
        title,
        info["terms"],
        info["groups_test"],
        {k: round(v["rmse"], 4) for k, v in info["scores"].items()},
    )
    print(info["equation"])


run("high_speed", X[:, 3] == 71.3)
for i, test in enumerate(split_groups(g, 87, 5)):
    run("fold" + str(i), test)
oof = pd.concat(scored[1:])
assert oof.row.nunique() == len(oof) == len(y)
cases["pooled"] = {
    m: metric(oof.actual, oof[m])
    for m in ["mean", "linear", "quadratic", "search", "ridge2"]
}
print("pooled", cases["pooled"])
(OUT / "airfoil.json").write_text(json.dumps(cases, indent=2), encoding="utf8")
pd.concat(scored).to_csv(OUT / "predictions.csv", index=False)
# Known relation, noisy observations, and pure noise. No exactness claim based on RMSE.
checks = []
for seed in range(30):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.5, 3, (400, 4))
    X[300:, 0] = rng.uniform(3, 5, 100)
    g = np.arange(len(X))
    test = g >= 300
    y0 = 0.4 + 2.7 * (X[:, 0] ** 2) / X[:, 1]
    noise = rng.normal(size=len(g))
    for label, sd in [("exact", 0), ("noise1", 0.01), ("noise10", 0.1), ("null", None)]:
        y = noise.copy() if sd is None else y0.copy()
        if sd is not None:
            y[:300] += sd * noise[:300] * y0[:300].std()
        info, _ = compare(X, y, ["x", "z", "u", "v"], g, test, seed=87)
        checks.append(
            dict(
                task=label,
                seed=seed,
                terms=info["terms"],
                formula=info["equation"],
                structure=info["terms"] == 1 and "(x^2/z)" in info["equation"],
                **{k: v["rmse"] for k, v in info["scores"].items()},
            )
        )
c = pd.DataFrame(checks)
c.to_csv(OUT / "controls.csv", index=False)
print(
    c.groupby("task").agg(
        {"terms": "median", "structure": "sum", "search": "median", "mean": "median"}
    )
)
print("null nonconstant", int((c.query("task=='null'").terms > 0).sum()))
