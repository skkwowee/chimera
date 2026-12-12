"""Fixed-size training pools. Progress is atomic at the event and draw level."""

import fcntl
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from temporal import Predictor, transform

out = Path("outputs/chimera09/matched")
out.mkdir(parents=True, exist_ok=True)
lock = (out / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
stop = int(os.environ.get("CHIMERA_DEADLINE", "1797093960"))
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
d = pd.read_csv("outputs/chimera08/archive.csv")
h = np.load("outputs/chimera08/archive.npy").astype(np.float32)
h[..., :2] /= 1000
x = transform(h, d[["freeze_end", "tick", "side"]].values)
y = torch.tensor(d.expanded.to_numpy(copy=True), dtype=torch.float32)
meta = d.drop_duplicates("demo_index")
assert d.groupby("demo_index").size().min() >= 112
pools = ["mirage", "half", "other"]
sizes = [4, 8, 12]
seeds = [17, 41, 83]


def train(ids, test, seed):
    torch.manual_seed(seed)
    model = Predictor()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = np.random.default_rng(seed)
    batches = rng.integers(0, len(ids), (480, 192))
    pred = []
    for step, b in enumerate(batches, 1):
        idx = np.array([ids[i][j] for i, j in zip(b, rng.integers(0, [len(ids[i]) for i in b]))])
        logits = model(*(a[idx] for a in x))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (120, 240, 480):
            if time.time() >= stop:
                raise SystemExit("cutoff")
            with torch.no_grad():
                pred.append(
                    torch.cat(
                        [model(*(a[q] for a in x)).sigmoid() for q in np.array_split(test, 1 + len(test) // 512)]
                    ).numpy()
                )
    return np.stack(pred)


def evaluate(draw, event, number, cap):
    rng = np.random.default_rng(909000 + 100 * draw + number)
    train_meta = meta[meta.event != event]
    mir = train_meta[train_meta["map"] == "de_mirage"]
    other = train_meta[~train_meta.series.isin(mir.series)]

    def shuffled(frame):
        return frame.iloc[rng.permutation(len(frame))].drop_duplicates("series").demo_index.to_list()[:12]

    a, b = shuffled(mir), shuffled(other)
    assert len(a) == len(b) == 12
    test = np.flatnonzero(d.event == event)
    targets = d.iloc[test]
    ids = {i: rng.permutation(np.flatnonzero(d.demo_index == i))[:cap] for i in a + b}
    rows = []
    for size in sizes:
        for kind, demos in zip(pools, [a[:size], a[: size // 2] + b[: size // 2], b[:size]], strict=True):
            subsets = [ids[i] for i in demos]
            sample = d.iloc[np.concatenate(subsets)]
            assert sample.series.nunique() == size and not set(sample.series) & set(targets.series)
            if cap:
                assert len(sample) == cap * size
            preds = np.mean([train(subsets, test, s) for s in seeds], axis=0)
            for step, p in zip([120, 240, 480], preds, strict=True):
                loss = (p - targets.expanded) ** 2
                for label, mask in [
                    ("all", targets.seconds > 0),
                    ("mirage", targets["map"] == "de_mirage"),
                    ("other", targets["map"] != "de_mirage"),
                    ("late", targets.seconds >= 12),
                ]:
                    if mask.any():
                        rows.append(
                            [
                                draw,
                                event,
                                cap or "all",
                                size,
                                kind,
                                step,
                                label,
                                loss[mask].groupby(targets.series[mask]).mean().mean(),
                                len(sample),
                                " ".join(map(str, demos)),
                            ]
                        )
    frame = pd.DataFrame(
        rows,
        columns=[
            "draw",
            "event",
            "cap",
            "size",
            "pool",
            "step",
            "subset",
            "brier",
            "windows",
            "demos",
        ],
    )
    assert np.isfinite(frame.brier).all()
    return frame


def summarize():
    frame = pd.concat([pd.read_csv(p) for p in sorted(out.glob("fit_*.csv"))])
    keys = ["cap", "size", "step", "subset", "pool"]
    summary = frame.groupby(keys + ["event"]).brier.mean().groupby(level=keys).mean().unstack("pool")
    summary.to_csv(out / "summary.csv")


for draw in range(16):
    for cap in [112, None]:
        for i, e in enumerate(sorted(d.event.unique())):
            path = out / f"fit_{draw:02}_{cap}_{i}.csv"
            if path.exists():
                continue
            if time.time() >= stop:
                raise SystemExit("cutoff")
            res = evaluate(draw, e, i, cap)
            res.to_csv(path.with_suffix(".tmp"), index=False)
            os.replace(path.with_suffix(".tmp"), path)
            print(time.strftime("%F %T"), path.name, flush=True)
        summarize()
print("complete")
