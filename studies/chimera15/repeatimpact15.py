"""Estimate whether earlier-round deviations add information beyond current team spread."""

import numpy as np
import pandas as pd
from candidate15 import construct
from centroid15 import features
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import fit_offsets, update
from quietgate15 import gate
from repetition15 import history
from routecontrast15 import MODES, REPEAT, adjusted
from sixscene15 import update as mix
from sklearn.linear_model import LogisticRegression
from stackmark15 import apply, inputs
from swing15 import DEST, partition, round_weights, weights


def references(d, h, y, dev, m, x):
    n = len(dev)
    gate = np.load(DEST / "clockgate-teams-exact-mass.npy")
    base = construct(m["candidate"])["both"]
    live = h[:n, -1, :, 5] > 0
    extra = views(np.load(DEST / "dense_local.npy", mmap_mode="r"))
    offsets = {}
    for key, channel, t in (
        ("change", "now", np.where(y < 3, y != 1, -1)),
        ("direction", "recent", np.where(np.isin(y, [0, 2]), y == 2, -1)),
    ):
        value = np.full(n, np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            value[te] = fit_offsets(d, x, extra[channel], t, tr, te)
        offsets[key] = value
    out = {}
    for block, prefix, modes in (("initial", "substitute", MODES), ("fresh", "routeconfirm", REPEAT)):
        a = np.load(DEST / f"{prefix}-partial.npy")[:, :, [0, 2]].sum(2)
        p = np.load(DEST / f"{prefix}-altered.npy", mmap_mode="r")[:, :, modes.index("routes"), :10].astype(float)
        q = mix(base, adjusted(a, p, live)["probability"])
        q[:, :3] *= gate[:, :3].sum(1, keepdims=True) / q[:, :3].sum(1, keepdims=True)
        q[:, 3:] = gate[:, 3:]
        out[block] = apply(q, offsets)
    return out


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    truth = np.eye(5)[y[:n]]
    w = weights(dev)
    for key, brier in (("initial", 0.340481), ("fresh", 0.340656)):
        np.testing.assert_allclose(w @ ((ref[key] - truth) ** 2).sum(1), brier, atol=6e-7)
    count, z = history(d, h)
    usable = count > 0
    blocks = {
        key: z[:, :, :, k, :].reshape(len(d), -1) for k, key in enumerate(("formation", "slot", "shift", "pairs"))
    }
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3) / 1000
    within = np.linalg.norm(pos[:, :, :, :, None] - pos[:, :, :, None, :], axis=-1).mean(1)
    blocks["within"] = np.stack([within.mean((2, 3)), within.max((2, 3))], axis=-1).reshape(len(d), -1)
    spread = features(h).reshape(len(d), -1)
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    t = np.where(y < 3, y != 1, -1)
    records = []
    for split in ("teams", "maps"):
        logits = {key: np.zeros(n) for key in ("base", "spread", *blocks, "both", "adjusted")}
        seen = np.zeros(n, int)
        for fold in range(8):
            tr, te = partition(d, fold)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[usable[tr] & (t[tr] >= 0) & ~same[tr]]
                test = te[usable[te] & (same[te] if name is not None else True)]
                if not len(test):
                    continue
                seen[test] += 1
                wt = round_weights(d.iloc[train])

                def scale(v, train=train, test=test):
                    mu, sd = v[train].mean(0), v[train].std(0).clip(min=1e-4)
                    return ((v[np.r_[train, test]] - mu) / sd).clip(-6, 6)

                c = scale(state)
                a = 0.25 * scale(spread)
                hist = {key: 0.25 * scale(v) for key, v in blocks.items()}
                for key in logits:
                    if key == "base":
                        design = c
                    elif key == "spread":
                        design = np.c_[c, a]
                    elif key == "adjusted":
                        design = np.c_[c, hist["within"], hist["pairs"]]
                    elif key == "both":
                        design = np.c_[c, a, hist["slot"]]
                    else:
                        design = np.c_[c, hist[key]]
                    model = LogisticRegression(C=0.005, max_iter=400).fit(
                        design[: len(train)], t[train], sample_weight=wt / wt.mean()
                    )
                    logits[key][test] = model.decision_function(design[len(train) :])
        np.testing.assert_array_equal(seen, usable[:n])
        for ctrl, recipe in (
            ("base", "pairs"),
            ("base", "within"),
            ("within", "adjusted"),
            ("base", "spread"),
            ("base", "slot"),
            ("base", "formation"),
            ("base", "shift"),
            ("spread", "both"),
        ):
            delta = logits[recipe] - logits[ctrl]
            for block, q in ref.items():
                p = update(q, delta, "change")
                np.testing.assert_allclose(p[~usable[:n]], q[~usable[:n]], atol=1e-7)
                old = ((q - truth) ** 2).sum(1)
                new = ((p - truth) ** 2).sum(1)
                by = pd.Series(w * (old - new)).groupby(dev["map"].to_numpy()).sum()
                records.append(
                    dict(
                        split=split,
                        block=block,
                        control=ctrl,
                        recipe=recipe,
                        affected=seen.sum(),
                        quiet=w @ (quiet * (old - new)),
                        log_gain=w @ np.log((p[np.arange(n), y[:n]] + 1e-10) / (q[np.arange(n), y[:n]] + 1e-10)),
                        reference=w @ old,
                        brier=w @ new,
                        maps=(by > 0).sum(),
                        **interval(dev, w, old - new),
                    )
                )
        print(split, flush=True)
    table = pd.DataFrame(records)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "repeatimpact.csv", index=False)


if __name__ == "__main__":
    main()
