"""Small controlled CPU comparison. The original model classes propose tokens only."""

from pathlib import Path
import csv, importlib, itertools, sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
torch.set_num_threads(2)
# This wheel no longer provides the TorchScript decorator. Use eager mode.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f: f
VMS = {
    n: importlib.import_module(n + ".model_core.vm")
    for n in ["AlphaGPT", "AlphaMaster"]
}
BATCH, STEPS = 32, 16


def probe():
    for name, mod in VMS.items():
        v = mod.FORMULA_VOCAB
        vm = mod.StackVM()

        def run(x):
            return vm.execute([0, 1, v.token_names.index("MUL")], x).flatten()

        x = torch.tensor([[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]])
        print(
            name,
            "features/ops",
            v.feature_count,
            len(v.operator_names),
            "raw 10/18/28",
            run(x).tolist(),
            "reversed then restored",
            run(x.flip(-1)).flip(0).tolist(),
            "nonzero first 499 of 500",
            int(
                run(torch.stack([torch.arange(1.0, 501.0), torch.ones(500)])[None])[
                    :499
                ].count_nonzero()
            ),
        )
        if "JUMP" in v.operator_names:
            a = torch.zeros((1, 1, 30))
            a[0, 0, 14] = 10
            jump = lambda t: vm.execute([0, v.token_names.index("JUMP")], t)[
                0, 14
            ].item()
            v0 = jump(a)
            a[0, 0, 29] = 1000
            print(name, "JUMP at 14 before/after changing only point 29", v0, jump(a))


# Search grammar ((feature op feature) op feature). Fit intercept and slope on training only.
def tabulate():
    rng = np.random.default_rng(72)
    X = rng.uniform(0.5, 3, (4, 400))
    y = 0.4 + 2.7 * X[0] ** 2 / X[1]
    y[:240] += rng.normal(0, 0.01 * y[:240].std(), 240)
    fit = y[:240]
    center = fit - fit.mean()
    out = []
    ops = [np.add, np.subtract, np.multiply, np.divide]
    for a, b, r, c, s in itertools.product(range(4), repeat=5):
        f = ops[s](ops[r](X[a], X[b]), X[c])
        if not np.isfinite(f).all() or f[:240].std() < 1e-9:
            out.append((-1.0, np.nan, False))
            continue
        g = f[:240] - f[:240].mean()
        k = g @ center / (g @ g)
        residual = center - k * g
        test = y[240:] - (fit.mean() + k * (f[240:] - f[:240].mean()))
        # For this grammar a pure multiplicative expression has exact integer powers.
        powers = np.eye(4, dtype=int)
        ex = (
            powers[a]
            + (1 if r == 2 else -1) * powers[b]
            + (1 if s == 2 else -1) * powers[c]
        )
        correct = r >= 2 and s >= 2 and list(ex) == [2, -1, 0, 0]
        out.append(
            (
                1 - residual @ residual / (center @ center),
                np.sqrt(np.mean(test**2)),
                correct,
            )
        )
    return np.array(out)


def sample(name, seed, table):
    torch.manual_seed(seed)
    if name != "uniform":
        model = importlib.import_module(name + ".model_core.alphagpt").AlphaGPT()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0008)
        op = [model.vocab.index(n) for n in ["ADD", "SUB", "MUL", "DIV"]]
    seen = []
    for step in range(STEPS):
        ids = torch.zeros(BATCH, dtype=torch.long)
        if name == "uniform":
            ids = torch.randint(1024, (BATCH,))
        else:
            seq = torch.zeros((BATCH, 1), dtype=torch.long)
            logp = 0
            ent = 0
            for pos in range(5):
                options = torch.tensor(op if pos in [2, 4] else [0, 1, 2, 3])
                logits = model(seq)[0][:, options]
                dist = torch.distributions.Categorical(logits=logits)
                choice = dist.sample()
                logp = logp + dist.log_prob(choice)
                ent = ent + dist.entropy()
                ids = ids * 4 + choice
                seq = torch.cat((seq, options[choice][:, None]), dim=1)
            reward = torch.tensor(table[ids.numpy(), 0], dtype=torch.float32)
            adv = (reward - reward.mean()) / (reward.std() + 1e-6)
            loss = -(logp * adv + 0.02 * ent).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        seen.extend(ids.tolist())
    win = seen[int(np.argmax(table[seen, 0]))]
    return dict(
        method=name,
        seed=seed,
        budget=len(seen),
        unique=len(set(seen)),
        best_id=win,
        train_r2=table[win, 0],
        test_rmse=table[win, 1],
        recovered=int(table[win, 2]),
    )


if __name__ == "__main__":
    probe()
    with np.errstate(all="ignore"):
        table = tabulate()
    print("exhaustive best", table[table[:, 0].argmax()])
    with (ROOT / "results/network.csv").open("w", newline="") as f:
        writer = None
        for name in ["uniform", "AlphaGPT", "AlphaMaster"]:
            for seed in range(10):
                d = sample(name, seed, table)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=d.keys())
                    writer.writeheader()
                writer.writerow(d)
                f.flush()
                print(name, seed, d["unique"], d["recovered"], flush=True)
