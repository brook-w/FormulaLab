"""Compare fixed dictionaries on synthetic targets and held-out experimental groups."""

import numpy as np
import pandas as pd
from formulas import ROOT, OUT, compare, split_groups


def synthetic():
    rows = []
    g = np.arange(500)
    for seed in range(30):
        rng = np.random.default_rng(seed)
        X = rng.uniform(0.5, 3, (500, 4))
        X[400:, 0] = rng.uniform(4, 6, 100)
        x, z, u, v = X.T
        signal = 4 + 1.8 * (x + z) / (u + v)
        noise = rng.normal(size=len(g))
        noisy = signal.copy()
        noisy[:300] += 0.01 * signal[:300].std() * noise[:300]
        for task, y in [("exact", signal), ("noise1", noisy), ("null", noise)]:
            for nested in (False, True):
                info, pred = compare(
                    X, y, ["x", "z", "u", "v"], g, g >= 300, nested=nested
                )
                err = (pred["search"] - y[300:]) ** 2
                rows.append(
                    dict(
                        seed=seed,
                        task=task,
                        nested=nested,
                        candidates=info["candidates"],
                        terms=info["terms"],
                        formula=info["equation"],
                        match=int(
                            info["terms"] == 1 and "((x+z)/(u+v))" in info["equation"]
                        ),
                        inside=np.sqrt(err[:100].mean()),
                        outside=np.sqrt(err[100:].mean()),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nested_synthetic.csv", index=False)
    print(
        df.groupby(["task", "nested"])
        .agg(
            {
                "match": "sum",
                "terms": "sum",
                "inside": "median",
                "outside": "median",
                "candidates": "first",
            }
        )
        .to_string(),
        flush=True,
    )


def grouped():
    rows = []
    for name, target, group, features, n in [
        ("airfoil", "db", "group", "freq angle chord speed thick", 5),
        (
            "buildings",
            "heat",
            "shape_id",
            "compact surface wall roof height glazing",
            12,
        ),
        (
            "buildings",
            "cool",
            "shape_id",
            "compact surface wall roof height glazing",
            12,
        ),
    ]:
        df = pd.read_csv(ROOT / "data" / f"{name}.csv")
        names = features.split()
        X = df[names].to_numpy(float)
        y = df[target].to_numpy(float)
        g = df[group].to_numpy()
        splits = [(target, i, m) for i, m in enumerate(split_groups(g, 87, n))]
        if name == "airfoil":
            splits.append(("high_speed", 0, df.speed.to_numpy() == 71.3))
        for task, i, test in splits:
            for nested in (False, True):
                info, pred = compare(X, y, names, g, test, nested=nested)
                rows.append(
                    dict(
                        task=task,
                        fold=i,
                        nested=nested,
                        candidates=info["candidates"],
                        rows=test.sum(),
                        formula=info["equation"],
                        terms=info["terms"],
                        sse=np.sum((pred["search"] - y[test]) ** 2),
                        ridge_sse=np.sum((pred["ridge2"] - y[test]) ** 2),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nested_grouped.csv", index=False)
    agg = df.groupby(["task", "nested"])[["sse", "ridge_sse", "rows"]].sum()
    print(np.sqrt(agg[["sse", "ridge_sse"]].div(agg.rows, axis=0)))


if __name__ == "__main__":
    synthetic()
    grouped()
