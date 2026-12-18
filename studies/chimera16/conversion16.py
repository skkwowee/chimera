"""Exploratory winner corrections after inspecting development residuals."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def budget(h):
    past = np.load(OUT / "retakeprogress-local.npz")
    ix = past["ix"]
    ct = h[ix, -1, 5:, 5] > 0
    elapsed = np.load(DEST / "clock_local.npy")[ix, 0]
    kit = np.load(OUT / "kits-local.npy")[ix, -1, 5:] > 0
    active = (np.load(DEST / "observed_local.npy", mmap_mode="r")[ix, -1, 5:, 3] > 0) & ct
    flags = {}
    for name, k in dict(current=kit, instant=np.ones_like(kit), clock=kit).items():
        time = 40 - elapsed[:, None] - 10 + 5 * k
        if name != "clock":
            time -= past["length"][:, -1] / 250
        use = np.zeros(len(h), bool)
        use[ix] = (np.where(ct, time, -np.inf).max(1) <= 0) & ct.any(1) & ~active.any(1)
        flags[name] = use
    return flags


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    state = context(d, h)[1]
    mem = np.load(OUT / "duelmemory-local.npy")
    live = h[:, -1, :, 5] > 0
    peer = np.broadcast_to((np.arange(10) // 5) * 5 + (np.arange(10) + 1) % 5, live.shape)
    x = h[:, -1]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"].any((1, 2))

    def diff(z):
        return z[:, :5].sum(1).astype(float) - z[:, 5:].sum(1)

    parity = diff(live) == 0
    awp = inv[:, :, 6] * live
    aw = diff(awp)
    adv = np.sign(aw) * parity
    premium = diff(inv[:, :, 6:10].any(2) * live)
    base = np.c_[state, premium / 5, diff(inv[:, :, 1:6].sum(2) * live) / 10, parity, fire]
    control = np.c_[base, aw, adv, adv * fire]

    def form(history):
        rounds = history[:, :, 0].sum(1)
        ratio = history[:, :, 1:] / (history[:, :, 0, None] + 6)
        return np.c_[rounds / 100, ratio.sum(1)]

    net = mem[:, :, :, 1:] - mem.transpose(0, 2, 1, 3)[:, :, :, 1:]
    z = np.concatenate([mem[:, :, :, :1], net], 3)

    def history(shuffle):
        player = z.sum(2)
        if shuffle:
            player = player[np.arange(len(h))[:, None], peer]
        v = player[:, :, 1:] / (player[:, :, :1] / 5 + 8)
        relative = v - v.reshape(len(h), 2, 5, 3).mean(2)[:, np.arange(10) // 5]
        return np.column_stack([diff(relative * mask[:, :, None]) for mask in (live, awp, x[:, :, 5] / 100 * live)])

    direct = (live[:, :, None] & live[:, None, :])[:, :5, 5:]
    pair = form((z[:, :5, 5:] * direct[:, :, :, None]).reshape(len(h), 25, 4))
    models = dict(
        base=base,
        inventory=control,
        form=np.c_[control, history(False)],
        rotated=np.c_[control, history(True)],
        pair=np.c_[control, history(False), pair],
    )
    flags = budget(h)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        raw = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            for k, v in models.items():
                model = LogisticRegression(C=0.25, max_iter=500).fit(v[tr], d.win.to_numpy()[tr])
                raw[k][te] = model.predict_proba(v[te])[:, 1]

        def move(z, ref=ref):
            return np.where(z[:n] != 0, expit(logit(ref.clip(1e-7, 1 - 1e-7)) - 0.15 * z[:n]), ref)

        pred = dict(
            ref=ref,
            awp=move(adv),
            rifle=move(parity * np.sign(premium)),
            fire=move(adv * fire),
            quiet=move(adv * ~fire),
            allcounts=move(np.sign(aw)),
        )
        for k, v in raw.items():
            if k != "base":
                pred[k] = (ref + 0.5 * (v - raw["base" if k == "inventory" else "inventory"])).clip(0, 1)
        for name, f in flags.items():
            pred[name] = ref + 0.75 * (1 - ref) * f[:n]
            pred[name + "_awp"] = pred["awp"] + 0.75 * (1 - pred["awp"]) * f[:n]
        for k, p in pred.items():
            assert np.isfinite(p).all()
            gain = (ref - y) ** 2 - (p - y) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    changed=(abs(p - ref) > 1e-8).sum(),
                    brier=w @ (p - y) ** 2,
                    ece=score(p, y, w)["ece"],
                    **interval(dev, w, gain),
                )
            )
        np.savez(OUT / f"conversion-{split}-local.npz", **pred)
    pd.DataFrame(rows).to_csv(OUT / "conversion.csv", index=False)


if __name__ == "__main__":
    main()
