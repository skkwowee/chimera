"""Chimera 08. Fixed-budget event transfer for Deep Sets."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import temporal as net
import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
out = Path("outputs/chimera08")
src = Path("outputs/chimera07/prior")
fields = ["freeze_end", "tick", "side"]
seeds = net.SEEDS


def prepare():
    records = json.loads((src / "c3/outputs/scores.json").read_text())["source_info"]
    records += json.loads((src / "stage2/ancient/manifest.json").read_text())
    labels = pd.concat(
        [
            pd.read_csv(src / "c3/outputs/predictions.csv"),
            pd.read_csv(src / "stage2/results/windows.csv").assign(demo_index=lambda d: d.demo_index + 44),
        ],
        ignore_index=True,
    )
    frames = []
    for k, r in enumerate(records):
        path = src / (f"c2/sample/{r['match']}-{r['map']}.npz" if k < 44 else f"stage2/ancient/{k - 44:02}.npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r.get("compressed_sha", r.get("cache_sha"))
        z = np.load(path)
        idx = labels.demo_index == k
        np.testing.assert_array_equal(z["meta"], labels.loc[idx, fields])
        h = z["positions"]
        i, j = np.triu_indices(5, 1)
        v = h[:, -1, :, 2] > 0
        keep = v[:, i] & v[:, j]

        def spread(p, mask=keep, a=i, b=j):
            return (np.linalg.norm(p[:, a] - p[:, b], axis=-1) * mask).sum(1) / mask.sum(1)

        np.testing.assert_array_equal(spread(z["future"]) - spread(h[:, -1, :, :2]) > 100, labels.loc[idx, "expanded"])
        frames.append(h)
    labels["series"] = [records[k]["match"] for k in labels.demo_index]
    labels["event"] = [
        records[k]["event"].replace(" Season 23 Finals", " Season 23").replace(" Season 23 Stage 2", " Season 23")
        for k in labels.demo_index
    ]
    labels["map"] = ["de_" + records[k]["map"].removeprefix("de_") for k in labels.demo_index]
    labels["seconds"] = (labels.tick - labels.freeze_end) / 64
    labels[fields + ["demo_index", "series", "event", "map", "seconds", "expanded", "learned"]].to_csv(
        out / "archive.csv", index=False
    )
    np.save(out / "archive.npy", np.concatenate(frames))


def inputs(path, d):
    h = np.load(path).astype(np.float32)
    h[..., :2] /= 1000
    return net.transform(h, d[fields].values)


if not (out / "archive.npy").exists():
    prepare()
d = pd.read_csv(out / "archive.csv")
t = pd.read_csv(out / "windows.csv")
assert len(d) == 30158 and d.series.nunique() == 48 and d.event.nunique() == 10
assert d.groupby("series").event.nunique().max() == 1
assert set(t.series) == {2398107, 2398108} and not set(t.series) & set(d.series)
assert not d.event.str.contains("StarSeries").any()
assert len(t) == 3244 and t.demo.nunique() == 6
x = inputs(out / "archive.npy", d)
xt = inputs(out / "history.npy", t)
g = d.series.to_numpy(copy=True)
y = d.expanded.to_numpy(copy=True)


def fit(train, features, save=False):
    ids = np.unique(g[train])
    # Restrict inputs before sampling so Mirage-only matches cannot contribute other maps.
    z = tuple(q[train] for q in x)
    scores = []
    for s in seeds:
        model = net.train(z, y[train], g[train], ids, s, False)
        if save:
            np.savez(out / f"{save}_{s}.npz", **{k: q.numpy() for k, q in model.state_dict().items()})
        scores.append(net.score(model, features))
    return np.stack(scores, axis=1)


mir = d["map"].eq("de_mirage").to_numpy(copy=True)
for event in sorted(d.event.unique()):
    ix = d.event.eq(event).to_numpy(copy=True)
    assert not set(g[ix]) & set(g[~ix])
    for name, mask in [("mirage", mir), ("multi", np.ones(len(d), bool))]:
        d.loc[ix, name] = fit(mask & ~ix, tuple(q[ix] for q in x)).mean(1)
    print("Held out", event, flush=True)
assert d[["mirage", "multi"]].notna().all().all()
d.to_csv(out / "crossfit.csv", index=False)
for name, mask in [("original", None), ("mirage", mir), ("multi", np.ones(len(d), bool))]:
    if mask is None:
        models = [net.restore(out / f"learned_{s}.npz") for s in seeds]
        check = d.demo_index.ge(10).to_numpy(copy=True)
        replay = np.mean([net.score(m, tuple(q[check] for q in x)) for m in models], axis=0)
        np.testing.assert_allclose(replay, d.learned[check], atol=2e-6)
        pred = np.stack([net.score(m, xt) for m in models], axis=1)
    else:
        pred = fit(mask, xt, name)
    for col, s in enumerate(seeds):
        t[f"{name}_{s}"] = pred[:, col]
    t[name] = pred.mean(1)
t.to_csv(out / "predictions.csv", index=False)


def report(label, frame, cols):
    errors = frame[cols].sub(frame.expanded, axis=0).pow(2)
    scores = errors.groupby(frame.series).mean()
    if "event" in frame:
        scores = scores.groupby(frame.groupby("series").event.first()).mean()
    scores.to_csv(out / f"{label}.csv")
    print(label, len(frame), scores.mean().round(6).to_dict(), int((scores.multi < scores.mirage).sum()), len(scores))
    if label in ["events", "all"]:
        print(scores.to_string())


for label, frame in [("events", d), ("mirage_only", d[mir]), ("other_maps", d[~mir])]:
    report(label, frame, ["mirage", "multi"])
for label, frame in [
    ("all", t),
    ("late", t[t.seconds >= 12]),
    ("unseen", t[t["map"].isin(["de_cache", "de_anubis"])]),
    ("full", t[t.full]),
]:
    report(label, frame, ["original", "mirage", "multi"])
