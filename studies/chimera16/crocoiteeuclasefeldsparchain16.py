"""Does the responding player then get countertraded? Ex ante chain scores."""

import numpy as np
import pandas as pd
from crocoiteeuclasefeldsparanswer16 import FILE, OUT, SPLITS, data, load, order, predict, score, units
from crocoiteeuclaselapisisolate16 import m
from crocoitefeednet16 import degrees


def main():
    b, z, d, plan = load()
    n, k, y, good, reply, lag, cuts, ids, r, t = data(b, z)
    i, g, time, valid, tie = order(b)
    target = (reply & valid & (i[:, 1] == g[:, 0])).astype(float)
    risk = reply & ~tie
    print(risk.sum(), target.sum())
    plan = units(dict(r=ids), r, dict(all=~tie, returned=risk))
    s = b["s"]
    u = z["x"][s, 4]
    j = (1 - k[:, None] // 5) * 5 + np.arange(5)
    rivals = 5 * (k[:, None] // 5) + np.arange(5)
    others = b["alive"][n[:, None], rivals] & (rivals != k[:, None])
    dist = np.linalg.norm(u[n[:, None, None], j[:, :, None], :3] - u[n[:, None, None], rivals[:, None, :], :3], axis=-1)
    near = np.exp(-dist / 650) * others[:, None]
    aim = degrees(u)[n[:, None, None], rivals[:, None, :], j[:, :, None]]
    visible = z["view"][s, 3][n[:, None, None], rivals[:, None, :], j[:, :, None]]
    ready = np.exp(-aim / 25) * others[:, None] * (u[n[:, None], rivals, 14, None].transpose(0, 2, 1) <= 0)
    live = b["mask"][n, k]
    context = np.stack([live * others.sum(1)[:, None] / 5, live * live.sum(1)[:, None] / 5], 2)
    spatial = np.stack([near.max(2), near.sum(2), ready.max(2), (ready * visible).max(2)], 2)

    def center(x):
        return (x * live[:, :, None]).sum(1, keepdims=True) / live.sum(1)[:, None, None]

    group = context + 0.0
    group = np.concatenate([group, np.broadcast_to(center(spatial), spatial.shape)], 2)
    design = dict(count=context, group=group, person=np.concatenate([group, spatial - center(spatial)], 2))
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            key = split + "_cover"
            p = predict(a, key, n, k)["mix"]
            seq = a[key + "_seq"].reshape(-1, 10, 5).astype(float)
            # After k dies remove their incoming and outgoing edges.
            seq[n, k] = 0
            seq[n[:, None], j, k[:, None] % 5] = 0
            after = seq[n[:, None], j].sum(2) / (1 + seq.sum((1, 2))[:, None])
            value = {"order": after}
            for mode, x in design.items():
                est = np.zeros_like(p)
                for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                    use = train & risk
                    xx = (x[use] * y[use, :, None]).sum(1)
                    w = m.logistic(np.c_[np.ones(len(xx)), 3 * xx], target[use], penalty=12)
                    est[test] = m.expit(w[0] + 3 * x[test] @ w[1:])
                value[mode] = est * (others.any(1)[:, None])
            value["blend"] = (after + value["person"]) * 0.5
            # Price win conditional on a reply and subsequent loss of its shooter.
            outcomes = b["win"]
            sign = np.where(k < 5, -1.0, 1.0)
            prob = p.sum(1)
            forecasts = {key: np.zeros(len(k)) for key in ["simple", "state", "flat", *value]}
            for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                train = tr & ~tie
                xx, st = m.transform(b["state"], train)
                xt = st(b["state"][te])
                forecasts["state"][te] = m.expit(xt @ m.logistic(xx, outcomes[train], penalty=120))
                extra = 3 * sign * reply
                beta = m.logistic(np.c_[xx, extra[train]], outcomes[train], penalty=120)
                base = xt @ beta[:-1]
                forecasts["simple"][te] = (1 - prob[te]) * m.expit(base) + prob[te] * m.expit(
                    base + 3 * sign[te] * beta[-1]
                )
                w = m.logistic(np.c_[xx, extra[train], 3 * sign[train] * target[train]], outcomes[train], penalty=120)
                base = xt @ w[:-2]
                win0 = m.expit(base)
                win1 = m.expit(base + 3 * sign[te] * w[-2])
                win2 = m.expit(base + 3 * sign[te] * w[-2:].sum())
                rates = {name: (p[te] * v[te]).sum(1) for name, v in value.items()}
                rates["flat"] = prob[te] * target[train].sum() / reply[train].sum()
                for key, q in rates.items():
                    forecasts[key][te] = (1 - prob[te]) * win0 + (prob[te] - q) * win1 + q * win2
            costs = {key: ((v - outcomes) ** 2)[:, None] for key, v in forecasts.items()}
            for ref in ("simple", "state", "flat"):
                score(rows, d, {"all": plan["all"]}, split, "price", costs, ["win"], ref)
            for scope, weights in (("all", p), ("returned", y)):
                loss = {name: ((target - (weights * v).sum(1)) ** 2)[:, None] for name, v in value.items()}
                for ref in ("order", "group"):
                    score(rows, d, {scope: plan[scope]}, split, "counter", loss, ["brier"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefeldsparchain.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
