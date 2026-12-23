"""Does path type carry winner information beyond casualty counts?
Train on realized classes and integrate every possible future at inference.
The observed path is never used for an evaluation prediction."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaselapisisolate16 import m, terms
from crocoiteeuclasepearlflow16 import COUNT
from crocoiteeuclasepearlsoft16 import FILE, OUT, PRICE, SPLITS, forecasts, labels, load, losses, score


def features(lost, role, mode):
    trade = (role == 2).astype(float)
    streak = (role == 3).astype(float)
    delta = lost[..., 1] - lost[..., 0]
    if mode == "trade":
        return trade[..., None]
    if mode == "streak":
        return streak[..., None]
    if mode == "both":
        return np.stack([trade, streak], -1)
    if mode == "repeat":
        return (delta * streak)[..., None]
    if mode == "all":
        return np.stack([trade, streak, delta * trade, delta * streak], -1)
    if mode == "multi":
        return (delta * (lost.sum(-1) > 1))[..., None]
    if mode == "plain":
        return trade[..., None] * 0
    raise KeyError(mode)


def main():
    b, z, d, plan = load()
    trade, streak, times, _, tie = labels(b, z)
    i, _, _, valid, _ = order(b)
    size = b["alive"].reshape(-1, 2, 5).sum(-1)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(-1)
    role = np.where(
        valid, np.select([trade, streak, i[:, 0] // 5 != i[:, 1] // 5], [2, 3, 4], 5), lost.sum(1).clip(max=1)
    )
    time = b["state"][:, 0]
    y = b["win"]
    rows = []
    grid = np.broadcast_to(COUNT, (6, 36, 2))
    kind = np.broadcast_to(np.arange(6)[:, None], (6, 36))
    base = terms(size, lost, time, "volume")
    query = terms(size[:, None], np.minimum(size[:, None], COUNT), time[:, None], "volume")
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            key = split + "_"
            x = a[key + "step"]
            p = a[key + "step_order"]
            mix = dict(forecasts(x, p))["mix"]
            mass = x[:, 2:, :36].sum(2)
            w = np.divide(mix[1], mass, out=np.ones_like(mass), where=mass > 0)
            new = x[:, :, :36].copy()
            new[:, 2:] *= w[:, :, None]
            np.testing.assert_allclose(new.sum(1), mix[0][:, :36], atol=1e-10)
            values = {}
            for mode in ("plain", "trade", "streak", "both", "all", "repeat", "multi"):
                observed = features(lost, role, mode)
                test = features(grid, kind, mode)
                pred = np.zeros((len(size), 2))
                for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                    st, transform = m.transform(b["state"], tr)
                    extra = observed[tr].copy()
                    if mode != "multi":
                        extra[tie[tr]] = 0
                    coef = m.logistic(np.c_[st, 4 * base[tr], 4 * extra], y[tr], penalty=120)
                    n = st.shape[1]
                    offset = transform(b["state"][te]) @ coef[:n]
                    board = offset[:, None] + query[te] @ (4 * coef[n : n + 2])
                    adj = test @ (4 * coef[n + 2 :])
                    price = m.expit(board[:, None, :] + adj)
                    for j, v in enumerate([x[:, :, :36], new]):
                        pred[te, j] = (price * v[te]).sum((1, 2))
                if mode == "plain":
                    np.testing.assert_allclose(
                        pred[:, 0], (x[:, :, :36].sum(1) * f[key + "volume_price"]).sum(1), atol=1e-6
                    )
                for j, name in enumerate(["raw", "mix"]):
                    values[name + mode] = losses(y, pred[:, j])
            for ref in ["rawplain", "mixplain"]:
                score(rows, d, {"all": plan["all"]}, split, "path", values, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
