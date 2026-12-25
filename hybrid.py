"""Optional fixed-budget ablation. No access to held-out values during search."""

from itertools import product
from time import perf_counter
import importlib
import numpy as np
import pandas as pd
from formulas import OUT

OPS = [np.add, np.subtract, np.multiply, np.divide]
TASKS = {
    "ratio": lambda x, z, u, v: (x + z) / (u + v),
    "contrast": lambda x, z, u, v: (x - z) * (u + v),
    "interaction": lambda x, z, u, v: x * z + u * v,
}
STEPS, BATCH = 16, 32


def catalog():
    # Postfix pair-pair grammar. Only canonicalize commutative operands.
    for a, b, r, c, d, s, t in product(range(4), repeat=7):
        if (r in (0, 2) and b < a) or (s in (0, 2) and d < c):
            continue
        if t in (0, 2) and (a, b, r) > (c, d, s):
            continue
        yield a, b, r, c, d, s, t


def canonical(row):
    a, b, r, c, d, s, t = map(int, row)
    if r in (0, 2) and b < a:
        a, b = b, a
    if s in (0, 2) and d < c:
        c, d = d, c
    if t in (0, 2) and (a, b, r) > (c, d, s):
        return c, d, s, a, b, r, t
    return a, b, r, c, d, s, t


SPACE = list(catalog())
INDEX = {code: i for i, code in enumerate(SPACE)}


def evaluate(code, X):
    a, b, r, c, d, s, t = code
    with np.errstate(all="ignore"):
        return OPS[t](OPS[r](X[a], X[b]), OPS[s](X[c], X[d]))


def fit(code, X, y):
    f = evaluate(code, X)
    if not np.isfinite(f).all() or f.std() < 1e-9:
        return -1.0, y.mean(), 0.0
    g = f - f.mean()
    center = y - y.mean()
    slope = g @ center / (g @ g)
    residual = center - slope * g
    return (
        1 - residual @ residual / (center @ center),
        y.mean() - slope * f.mean(),
        slope,
    )


class Policy:
    """Use the original small AlphaGPT for proposals, no financial operators."""

    def __init__(self, seed):
        from network import torch

        self.torch = torch
        torch.manual_seed(seed)
        self.model = importlib.import_module("AlphaGPT.model_core.alphagpt").AlphaGPT()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.0008)
        self.ops = torch.tensor(
            [self.model.vocab.index(k) for k in ("ADD", "SUB", "MUL", "DIV")]
        )

    def draw(self, n):
        torch = self.torch
        seq = torch.zeros(n, 1, dtype=torch.long)
        choices = []
        self.logp = self.entropy = 0.0
        for pos in range(7):
            options = self.ops if pos in (2, 5, 6) else torch.arange(4)
            dist = torch.distributions.Categorical(
                logits=self.model(seq)[0][:, options]
            )
            action = dist.sample()
            self.logp = self.logp + dist.log_prob(action)
            self.entropy = self.entropy + dist.entropy()
            seq = torch.cat([seq, options[action, None]], dim=1)
            choices.append(action)
        return torch.stack(choices, dim=1).tolist()

    def learn(self, rs):
        torch = self.torch
        reward = torch.tensor(rs, dtype=torch.float32)
        adv = (reward - reward.mean()) / (reward.std() + 1e-6)
        loss = -(self.logp * adv + 0.02 * self.entropy).mean()
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()


def search(X, y, seed, neural, elite, token_random=False):
    rng = np.random.default_rng(seed + 400)
    token_rng = np.random.default_rng(seed + 900)
    deck = list(rng.permutation(len(SPACE)))
    cache = {}
    policy = Policy(seed) if neural else None
    repeats = 0
    for _ in range(STEPS):
        top = sorted(cache, key=cache.get, reverse=True)[:16] if elite else []
        mutations = []
        if top:
            # Explore one-token edits of previously successful expressions.
            for _ in range(BATCH // 2):
                trial = list(SPACE[rng.choice(top)])
                j = rng.integers(7)
                trial[j] = (trial[j] + rng.integers(1, 4)) % 4
                mutations.append(trial)
        n = BATCH - len(mutations)
        proposals = policy.draw(n) if neural else [None] * n
        if token_random:
            proposals = token_rng.integers(4, size=(n, 7)).tolist()
        rewards = []
        for row in proposals + mutations:
            idx = INDEX[canonical(row)] if row is not None else None
            if idx is not None and idx in cache:
                rewards.append(cache[idx])
                repeats += 1
                idx = None
            if idx is None:
                while deck[-1] in cache:
                    deck.pop()
                fresh = deck.pop()
            else:
                fresh = idx
            cache[fresh] = fit(SPACE[fresh], X, y)[0]
            if idx is not None:
                rewards.append(cache[idx])
        if neural:
            # A repeated action gets its cached score, never the replacement's score.
            policy.learn(rewards[:n])
    assert len(cache) == STEPS * BATCH
    winner = max(cache, key=cache.get)
    return SPACE[winner], repeats, sum(v >= 0 for v in cache.values())


def experiment(task, seed, neural, elite, control=None):
    rng = np.random.default_rng(2000 + seed)
    X = rng.uniform(0.5, 3, (4, 300))
    fn = TASKS[task]
    y = 4 + 1.8 * fn(*X)
    y += rng.normal(0, 0.01 * y.std(), len(y))
    start = perf_counter()
    method = control or ("gpt" if neural else "random")
    if control == "exhaustive":
        scores = [fit(code, X, y)[0] for code in SPACE]
        code = SPACE[np.argmax(scores)]
        repeats, valid = 0, sum(s >= 0 for s in scores)
    else:
        code, repeats, valid = search(X, y, seed, neural, elite, control == "tokens")
    seconds = perf_counter() - start
    score, b, k = fit(code, X, y)
    Z = rng.uniform(0.5, 3, (4, 200))
    Z[0, 100:] = rng.uniform(4, 6, 100)
    truth = 4 + 1.8 * fn(*Z)
    f = evaluate(code, Z)
    pred = b + k * f
    # A numerical check up to shift/scale on fresh points, not symbolic proof.
    g = f - f.mean()
    centered = truth - truth.mean()
    match = (
        np.isfinite(f).all()
        and g @ g > 0
        and np.allclose(g * ((g @ centered) / (g @ g)), centered, rtol=1e-8, atol=1e-8)
    )
    err = (truth - pred) ** 2
    return dict(
        task=task,
        seed=seed,
        method=method + ("+elite" if elite else ""),
        budget=len(SPACE) if control == "exhaustive" else STEPS * BATCH,
        valid=valid,
        replacements=repeats,
        code=" ".join(map(str, code)),
        train_r2=score,
        match=int(match),
        inside=np.sqrt(err[:100].mean()),
        outside=np.sqrt(err[100:].mean()),
        seconds=seconds,
    )


def main(controls=False):
    print("catalog", len(SPACE), flush=True)
    rows = []
    for task in TASKS:
        for seed in range(10):
            if controls:
                for method, elite in [
                    ("tokens", False),
                    ("tokens", True),
                    ("exhaustive", False),
                ]:
                    rows.append(experiment(task, seed, False, elite, method))
            else:
                for neural, elite in product([False, True], repeat=2):
                    rows.append(experiment(task, seed, neural, elite))
            print(task, seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("hybrid_controls.csv" if controls else "hybrid.csv"), index=False)
    for by in [["task", "method"], ["method"]]:
        print(
            df.groupby(by)
            .agg(
                {
                    "match": "sum",
                    "inside": "median",
                    "outside": "median",
                    "seconds": "median",
                    "replacements": "mean",
                    "valid": "mean",
                }
            )
            .to_string()
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controls",
        action="store_true",
        help="run uniform token and exhaustive controls without PyTorch",
    )
    main(parser.parse_args().controls)
