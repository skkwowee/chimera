"""What changes when a candidate first victim can no longer cover allies?

Remove each potential victim's outgoing support, retaining pre-cut risk
to all remaining teammates. Compare reassignment within the same side.
Realized identity is used for conditional diagnostics and training only.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from replyedge16 import I, J, labels
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(d, h):
    s = h[:, -1]
    live = s[..., 5] > 0
    n = len(s)
    peer = peer_index(live)
    kind, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (clip > 0) & (reload == 0)
    data = np.load(OUT / "pastview-local.npz")
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0, :2].mean((3, 4), dtype="f").max(2)
    lane = np.zeros((n, 10, 10), "f")
    lane[:, I, J] = grid
    seen = data["possible"][:, -1]
    lane = np.maximum(seen, lane * (~data["smoke"][:, -1]) * (data["flash"][:, -1, :, None] <= 0))
    aim = np.exp(-degrees(s) / 20)
    attack = lane * (0.25 + 0.75 * aim) * ready[:, :, None]
    assert not attack[~live].any()
    support = np.zeros_like(attack)
    # i covers j if i can act against the same enemy threatening j.
    for i in range(10):
        support[:, i] = (attack[:, i, :, None] * attack).max(1)
        support[:, i, i] = 0
    dist = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[:, -1, :, :, 3]
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    near = np.exp(-dist / 500) * (same & ~np.eye(10, dtype=bool)) * live[:, :, None] * live[:, None, :]

    def loss(net):
        # Difference between strongest and second available supporter.
        first = net.max(1)
        runner = np.partition(net, -2, axis=1)[:, -2]
        impact = (net == first[:, None]) * (first - runner)[:, None]
        return np.stack([net.sum(2), impact.sum(2), impact.max(2)], 2)

    reach = loss(near)
    cover = loss(support)
    r, v = np.where(live & (live.reshape(n, 2, 5).sum(2).repeat(5, axis=1) > 1))
    own = np.arange(10) // 5 == v[:, None] // 5
    cols = [
        v // 5,
        d.seconds.to_numpy()[r] / 100,
        s[r, 0, 13],
        s[r, v, 5] / 100,
        s[r, v, 6] / 100,
        s[r, v, 7] / 5000,
        ready[r, v],
    ]
    for mask in [own, ~own]:
        active = live[r] & mask
        cols.extend(
            [active.sum(1), *(np.sum(s[r, :, i] * active, 1) / scale for i, scale in [(5, 100), (6, 100), (7, 5000)])]
        )
    base = np.column_stack(cols)
    # Hold total team structure and victim's incoming risk fixed.
    context = np.c_[
        base,
        attack[r, :, v].max(1),
        attack[r, v].max(1),
        support[r, :, v].max(1),
        (own * reach[r, :, 1]).sum(1),
        (own * cover[r, :, 1]).sum(1),
    ]
    alt = peer[r, v]
    assert (alt != v).all()
    return (
        r,
        v,
        dict(
            gear=base,
            context=context,
            degree=np.c_[context, reach[r, v, 0], cover[r, v, 0]],
            swap_loss=np.c_[context, reach[r, v, 0], cover[r, v, 0], reach[r, alt, 1:], cover[r, alt, 1:]],
            near=np.c_[context, reach[r, v]],
            cover=np.c_[context, cover[r, v]],
            full=np.c_[context, reach[r, v], cover[r, v]],
            peer=np.c_[context, reach[r, alt], cover[r, alt]],
        ),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    first, _ = labels(h[:, -1, :, 5] > 0)
    r, v, z = design(d, h)
    active = (first[:, :50] @ np.eye(10, dtype=bool)[J])[r, v]
    team = v // 5
    win = np.where(team == 0, d.win.to_numpy()[r], 1 - d.win.to_numpy()[r])
    when = np.load(OUT / "outcomes-local.npz")["when"]
    lag = when[r] - when[r, v, None]
    extra = ((np.arange(10) // 5 == team[:, None]) & (lag > 0) & (lag <= 128)).any(1)
    idx = active & (r < n)
    assert len(np.unique(r[idx])) == idx.sum()
    rows = []
    for split in ("teams", "maps"):
        mass = np.load(OUT / f"replyduel-{split}-local.npz")["duel"][:, :50] @ np.eye(10)[J]
        incumbent = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for task, y in [("conditional_win", win), ("another_loss_2s", extra)]:
            slope = np.zeros((n, 10))
            pred = {k: np.zeros((n, 10)) for k in z}
            for _, _, tr, te in folds(d, split == "maps"):
                train = active & np.isin(r, tr)
                test = np.isin(r, te)
                if not test.any():
                    continue
                if task == "another_loss_2s":
                    # Use the realized additional casualty only to train the conditional values.
                    model = LogisticRegression(C=0.25, max_iter=400).fit(
                        np.c_[z["gear"][train], extra[train]], win[train]
                    )
                    values = [
                        model.predict_proba(np.c_[z["gear"][test], np.full(test.sum(), level)])[:, 1]
                        for level in (0, 1)
                    ]
                    slope[r[test], v[test]] = values[1] - values[0]
                for key, x in z.items():
                    model = LogisticRegression(C=0.25, max_iter=400).fit(x[train], y[train])
                    pred[key][r[test], v[test]] = model.predict_proba(x[test])[:, 1]
            tasks = [(task, dev.iloc[r[idx]], y[idx], {k: p[r[idx], v[idx]] for k, p in pred.items()})]
            if task == "conditional_win":
                signed = mass * np.where(np.arange(10) < 5, 1, -1)
                final = {
                    k: np.clip(incumbent + 0.5 * ((p - pred["gear"]) * signed).sum(1), 0, 1) for k, p in pred.items()
                }
                tasks.append(("round", dev, dev.win.to_numpy(), final))
            else:
                event = np.zeros(n)
                event[r[idx]] = extra[idx]
                signed = mass * np.where(np.arange(10) < 5, 1, -1)
                tasks.append(("prospective_loss", dev, event, {k: (mass * p).sum(1) for k, p in pred.items()}))
                tasks.append(
                    (
                        "chain_win",
                        dev,
                        dev.win.to_numpy(),
                        {
                            k: np.clip(incumbent + 0.5 * (signed * slope * (p - pred["gear"])).sum(1), 0, 1)
                            for k, p in pred.items()
                        },
                    )
                )
            for name, frame, label, models in tasks:
                w = weights(frame)
                for a, b in [
                    ("gear", "context"),
                    ("gear", "full"),
                    ("degree", "full"),
                    ("swap_loss", "full"),
                    ("gear", "near"),
                    ("context", "near"),
                    ("context", "cover"),
                    ("context", "full"),
                    ("peer", "full"),
                ]:
                    left = (models[a] - label) ** 2
                    right = (models[b] - label) ** 2
                    rows.append(
                        dict(
                            split=split,
                            task=name,
                            windows=len(frame),
                            control=a,
                            model=b,
                            reference=w @ left,
                            brier=w @ right,
                            ece=score(models[b], label, w)["ece"],
                            **interval(frame, w, left - right),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "replysupport.csv", index=False)
    print(table.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
