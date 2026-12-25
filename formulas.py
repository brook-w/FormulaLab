"""Numeric table formula search. No external model, no eval, CPU only."""

import argparse, json
from itertools import combinations, combinations_with_replacement
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def dictionary(X, names, nested=False):
    # Enumerate exactly the same columns before the split; individual transformations
    # depend only on the row. Validity, scaling, screening and fitting use train only.
    terms = {}

    def add(k, v):
        if k in terms:
            raise ValueError("ambiguous column names")
        terms[k] = v

    def div(x, y):
        return np.divide(x, y, out=np.full_like(x, np.nan), where=np.abs(y) > 1e-10)

    with np.errstate(all="ignore"):
        for i, x in enumerate(X.T):
            add(names[i], x)
        for i, x in enumerate(X.T):
            for j, y in enumerate(X.T[i:], i):
                add(f"({names[i]}*{names[j]})", x * y)
        quad = len(terms)
        for i, x in enumerate(X.T):
            a = names[i]
            add(f"ln({a})", np.log(x))
            add(f"sqrt({a})", np.sqrt(x))
            add(f"(1/{a})", div(np.ones_like(x), x))
            add(f"ln({a})^2", np.log(x) ** 2)
            for j, y in enumerate(X.T):
                if i == j:
                    continue
                b = names[j]
                add(f"({a}/{b})", div(x, y))
                add(f"({a}^2/{b})", div(x * x, y))
                add(f"({a}*ln({b}))", x * np.log(y))
                if i < j:
                    add(f"(ln({a})*ln({b}))", np.log(x) * np.log(y))
        if nested:
            if not 2 <= len(names) <= 6:
                raise ValueError("nested mode needs 2 to 6 features")
            sums, differences, products = [], [], []
            for (a, x), (b, y) in combinations(zip(names, X.T), 2):
                sums.append((f"({a}+{b})", x + y))
                differences.append((f"({a}-{b})", x - y))
                products.append((f"({a}*{b})", x * y))
            pairs = sums + differences
            for a, x in pairs:
                for b, y in sums:
                    if a != b:
                        add(f"({a}/{b})", div(x, y))
            for (a, x), (b, y) in combinations_with_replacement(pairs, 2):
                add(f"({a}*{b})", x * y)
            for (a, x), (b, y) in combinations(products, 2):
                add(f"({a}+{b})", x + y)
                add(f"({a}-{b})", x - y)
    return np.column_stack(list(terms.values())), list(terms), quad


def split_groups(g, seed, n):
    u = np.unique(g)
    if len(u) < n:
        raise ValueError("too few groups")
    for fold in np.array_split(np.random.default_rng(seed).permutation(u), n):
        yield np.isin(g, fold)


def fit_path(A, y, tr, maxterms=8):
    # Forward regression: select the column with highest partial correlation.
    a = A[tr]
    b = y[tr]
    mu = b.mean()
    idx = []
    r = b - mu
    valid = np.isfinite(a).all(0)
    a = np.where(valid, a, 0.0)
    mean = a.mean(0)
    a = a - mean
    scale = np.linalg.norm(a, axis=0)
    valid &= scale > 1.0e-9
    a = a / np.where(valid, scale, 1.0)
    rem = a.copy()
    path = [([], np.array([mu]))]
    for _ in range(maxterms):
        lengths = np.linalg.norm(rem, axis=0)
        ok = valid & (lengths > 1e-8)
        if not ok.any() or np.linalg.norm(r) < 1e-10:
            path.append(path[-1])
            continue
        j = int(
            np.argmax(
                np.where(ok, np.abs(rem.T @ r) / np.maximum(lengths, 1e-10), -np.inf)
            )
        )
        q = rem[:, j] / lengths[j]
        rem -= np.outer(q, q @ rem)
        idx.append(j)
        valid[j] = False
        w = np.linalg.lstsq(a[:, idx], b - mu, rcond=1e-10)[0]
        r = b - mu - a[:, idx] @ w
        real = w / scale[idx]
        path.append((list(idx), np.r_[mu - mean[idx] @ real, real]))
    return path


def predict(A, fit):
    idx, w = fit
    return w[0] + A[:, idx] @ w[1:]


def equation(fit, labels):
    idx, w = fit
    return f"{w[0]:.12g}" + "".join(
        f" {c:+.12g}*{labels[j]}" for j, c in zip(idx, w[1:])
    )


def metric(y, p):
    if not np.isfinite(p).all():
        raise ValueError("formula undefined on unseen rows")
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
    }


def ridge(D, y, g, train, test, seed):
    """Regularized quadratic comparison added after detecting unstable ordinary LS."""
    penalties = 10.0 ** np.arange(-4, 4)

    def path(tr, te):
        mu = D[tr].mean(0)
        sd = D[tr].std(0)
        a = (D - mu) / np.where(sd > 1e-10, sd, 1.0)
        u, s, v = np.linalg.svd(a[tr], full_matrices=False)
        b = y[tr].mean()
        w = (s * (u.T @ (y[tr] - b)))[:, None] / (s[:, None] ** 2 + penalties)
        return b + (a[te] @ v.T) @ w

    loss = []
    for mask in split_groups(g[train], seed, 4):
        val = np.zeros(len(y), bool)
        val[train] = mask
        loss.append(
            np.sqrt(np.mean((y[val, None] - path(train & ~val, val)) ** 2, axis=0))
        )
    i = int(np.argmin(np.mean(loss, axis=0)))
    return path(train, test)[:, i]


def compare(X, y, names, g, test, seed=87, *, nested=False):
    if set(g[test]).intersection(g[~test]):
        raise ValueError("groups overlap")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("need finite data")
    A, labels, quad = dictionary(X, names, nested=nested)
    train = ~test
    folds = []
    for mask in split_groups(g[train], seed, 4):
        val = np.zeros(len(y), bool)
        val[train] = mask
        fits = fit_path(A, y, train & ~val)
        losses = []
        for fit in fits:
            p = predict(A[val], fit)
            losses.append(metric(y[val], p)["rmse"] if np.isfinite(p).all() else np.inf)
        folds.append(losses)
    scores = np.mean(folds, axis=0)
    # Smallest model within one standard error of the best inner-fold score.
    j = int(scores.argmin())
    tol = np.std(np.array(folds)[:, j], ddof=1) / np.sqrt(len(folds))
    k = int(np.flatnonzero(scores <= scores[j] + tol)[0])
    fit = fit_path(A, y, train)[k]
    preds = {"mean": np.full(test.sum(), y[train].mean())}
    for key, count in [("linear", len(names)), ("quadratic", quad)]:
        D = A[:, :count]
        center = D[train].mean(0)
        scale = D[train].std(0)
        D = (D - center) / np.where(scale > 1e-10, scale, 1.0)
        D = np.column_stack((np.ones(len(y)), D))
        preds[key] = D[test] @ np.linalg.lstsq(D[train], y[train], rcond=1e-10)[0]
    preds["search"] = predict(A[test], fit)
    preds["ridge2"] = ridge(A[:, :quad], y, g, train, test, seed)
    info = {
        "rows_train": int(train.sum()),
        "rows_test": int(test.sum()),
        "groups_train": len(set(g[train])),
        "groups_test": len(set(g[test])),
        "candidates": len(labels),
        "terms": len(fit[0]),
        "equation": equation(fit, labels),
        "scores": {m: metric(y[test], p) for m, p in preds.items()},
    }
    return info, preds


def main():
    p = argparse.ArgumentParser(
        description="Group-held-out formula search for finite numeric tables"
    )
    p.add_argument("csv", type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--group")
    p.add_argument(
        "--nested",
        action="store_true",
        help="include paired sums, products and ratios (2 to 6 inputs)",
    )
    p.add_argument("--seed", type=int, default=87)
    opts = p.parse_args()
    if not 1 <= len(set(opts.features)) == len(opts.features) <= 15:
        p.error("choose 1 to 15 distinct columns")
    if opts.nested and not 2 <= len(opts.features) <= 6:
        p.error("nested mode needs 2 to 6 features")
    if opts.target in opts.features or opts.group == opts.target:
        p.error("target leakage")
    d = pd.read_csv(opts.csv)
    if opts.group and d[opts.group].isna().any():
        p.error("missing group")
    g = d[opts.group].to_numpy() if opts.group else np.arange(len(d))
    info, _ = compare(
        d[opts.features].to_numpy(float),
        d[opts.target].to_numpy(float),
        opts.features,
        g,
        next(split_groups(g, opts.seed, 5)),
        opts.seed,
        nested=opts.nested,
    )
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
