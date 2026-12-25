from formulas import *
import hashlib

f = ROOT / "data/buildings.xlsx"
assert (
    hashlib.sha256(f.read_bytes()).hexdigest()
    == "0089fcffc1415e41e2ff63730cca5280efe54fc43d722dfde1b0aaa808e35dc4"
)
d = pd.read_excel(f)
X = d[["X1", "X2", "X3", "X4", "X5", "X7"]].to_numpy(float)
names = ["compact", "surface", "wall", "roof", "height", "glazing"]
_, g = np.unique(X[:, :5], axis=0, return_inverse=True)
assert len(set(g)) == 12 and np.all(np.bincount(g) == 64)
pd.DataFrame(X, columns=names).assign(shape_id=g, heat=d.Y1, cool=d.Y2).to_csv(
    ROOT / "data/buildings.csv", index=False
)
report = {}
for key in ("Y1", "Y2"):
    y = d[key].to_numpy(float)
    records = []
    results = []
    for test in split_groups(g, 87, 12):
        info, pred = compare(X, y, names, g, test)
        records.append(info)
        results.append(
            pd.DataFrame(pred).assign(
                row=np.where(test)[0], shape_id=g[test], actual=y[test]
            )
        )
    oof = pd.concat(results)
    assert oof.row.nunique() == len(oof) == 768
    scores = {
        m: metric(oof.actual, oof[m])
        for m in ["mean", "linear", "quadratic", "search", "ridge2"]
    }
    print(key, scores, "term counts", [q["terms"] for q in records])
    report[key] = {"scores": scores, "folds": records}
    oof.to_csv(OUT / (key + ".csv"), index=False)
(OUT / "buildings.json").write_text(json.dumps(report, indent=2), encoding="utf8")
checks = []
for seed in range(30):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.5, 3, (500, 4))
    a[400:, 0] = rng.uniform(4, 6, 100)
    b = 4 + 1.8 * (a[:, 0] + a[:, 1]) / (a[:, 2] + a[:, 3])
    for mode, slice_ in [
        ("interpolation", slice(300, 400)),
        ("extrapolation", slice(400, 500)),
    ]:
        idx = np.r_[0:300, slice_]
        n = np.arange(400)
        info, pred = compare(a[idx], b[idx], ["x", "z", "u", "v"], n, n >= 300)
        checks.append(
            dict(
                seed=seed,
                mode=mode,
                formula=info["equation"],
                **{k: v["rmse"] for k, v in info["scores"].items()},
            )
        )
df = pd.DataFrame(checks)
assert (df.groupby("seed").formula.nunique() == 1).all()
print(df.groupby("mode").median(numeric_only=True))
df.to_csv(OUT / "missing_rule.csv", index=False)
