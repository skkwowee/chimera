"""Spodumene. Specialize preemption and trade models on the wounded pair.

Follow-up to the general model's excessive preemption rate on that
particular pair. Refit only at nonfatal injuries inside each development
training fold. Within K dead, V survives, predict an ally beating V's
next hit. Within both dead, predict a trade first then a timely ally
if there was no trade. Combine with the GPU probabilities for both
deaths and K alone. Compare direct logits on the same features, the
all-pairs model, motion controls, stale or reassigned support angles
and removal of the estimated sound and firing features. Held predictions
never enter training. All forecasts use spectator information.
"""

import numpy as np
import pandas as pd
from balsavalue16 import design
from inletrole16 import fit, intercept
from monaziteear16 import START, indices, splits
from scipy.special import expit
from spodumenescore16 import OUT, SPLIT, boot, data, observed, path, read

TEST = ("still", "other", "past", "mute", "reverse")


def design_pair(z, d, ray, key):
    t = z["t"]
    n = len(t["r"])
    row = np.arange(n)
    i, j = t["threat"], t["hero"]
    mates = t["ally"]
    assert (mates.sum(1) > 0).all()
    x = t["pos"][:, :, 3]
    valid = t["live"]
    signal = t["signal"][:, :, :4]
    wait = z["wait"]
    ready = z["gun"][:, :, 8] * np.exp(-wait / 24)
    threat = indices(valid)[row, i] if key == "other" else i
    old = 1 if key == "past" else 3
    geom = t["geom"][row, old]
    eye = geom[row[:, None], np.arange(5), threat[:, None]]
    support = ray[row[:, None], 5 * np.arange(5) + threat[:, None] % 5, :, 3].copy()
    if key == "still":
        support[:, :, 1:] = support[:, :, :1]
    if key == "reverse":
        support = support[:, :, ::-1]
    if key == "past":
        support[:] = eye[..., 6, None]
    fire = signal[..., 0].max(2)
    sound = signal[..., 4:].max(2)
    if key == "mute":
        fire = fire * 0
        sound = sound * 0

    def best(a):
        return (a * mates).max(1)

    r = ready[:, :5]
    open_ = support.max(2)
    joint = best(r * open_)
    flash = x[:, :5, 14] > 0
    hero = d["edge"]
    attack = 5 * i + j % 5
    now = t["geom"][:, 3]
    feats = [
        z["count"],
        t["context"],
        ready[row, j],
        ready[row, i],
        wait[row, j] / 64,
        wait[row, i] / 64,
        x[row, j, 5:9] / [100, 100, 5000, 30],
        x[row, i, 5:9] / [100, 100, 5000, 30],
        z["gun"][row, j, :8],
        z["gun"][row, i, :8],
        fire[row, j],
        fire[row, i],
        sound[row, j],
        sound[row, i],
        now[row, i, j],
        now[row, j, i],
        ray[row, hero, :, 3],
        ray[row, attack, :, 3],
        best(r),
        best(eye[..., 6]),
        best(eye[..., 3]),
        best(eye[..., 0]),
        best(open_),
        joint,
        best(r * open_ * fire[:, :5]),
        best(r * open_ * (~flash)),
        best(r * open_ * sound[:, :5, 0]),
        best(r * open_ * sound[:, :5, 1]),
        best(eye[..., 6] * r),
        best(eye[..., 0] * eye[..., 3]),
        best(eye[..., 0] * r),
        best(open_ * x[:, :5, 5] / 100),
        (mates * r * open_).sum(1),
        joint * ready[row, i],
        joint * ready[row, j],
    ]
    feats.extend(best(r * f) for f in support.transpose(2, 0, 1))
    a = np.column_stack(feats).astype(float)
    assert np.isfinite(a).all()
    return a


def pair(z, d, p):
    t = z["t"]
    r = np.arange(len(t["r"]))
    edge = r, d["edge"]
    both = p["joint"][edge].astype(float)
    enemy = p["death"][r, t["threat"]].astype(float)
    victim = p["death"][r, t["hero"]].astype(float)
    law = np.column_stack([1 - victim - enemy + both, victim - both, enemy - both, both])
    loss = z["loss"]
    truth = np.eye(4)[(loss[r, t["hero"]] + 2 * loss[r, t["threat"]]).astype(int)]
    return law.clip(0, 1), truth, d["label"][edge].astype(float)


def prepare(z, d, keys=("local",) + TEST):
    with np.load(START) as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        ray = f["ray"]
    return {k: design_pair(z, d, ray, k) for k in keys}


def refit(z, d, stuff, s, p):
    n = len(z["r"])
    r = np.arange(n)
    selected = np.zeros(n, bool)
    selected[d["masks"]["wounded"]] = 1
    edge = r, d["edge"]
    law, truth, y = pair(z, d, p)
    assert (abs(law[selected].sum(1) - 1) < 2e-5).all()
    forecasts = {k: np.zeros_like(y) for k in [*stuff, "simple"]}
    forecasts.update(general=p["chain"][edge], direct=p["direct"][edge])
    for u, b in zip(*splits(z["d"], z["t"], s), strict=True):
        a = u & selected
        use = b & selected
        for k, raw in stuff.items():
            x = intercept(design(raw, a))

            def predict(m, v, x=x, a=a, use=use):
                active = a & m
                return expit(x[use] @ fit(x[active], v[active], 85))

            safe = predict(truth[:, 2] > 0, y[:, 0])
            trade = predict(truth[:, 3] > 0, y[:, 2])
            late = predict((truth[:, 3] > 0) & (y[:, 2] == 0), y[:, 1])
            forecasts[k][use] = np.column_stack(
                [law[use, 2] * safe, law[use, 3] * (1 - trade) * late, law[use, 3] * trade]
            )
            if k == "local":
                flat = np.column_stack([predict(selected, y[:, h]) for h in range(3)])
                forecasts["simple"][use] = flat / flat.sum(1, keepdims=True).clip(1)
    return forecasts


def errors(q, y):
    delta = q - y
    return dict(
        before=delta[:, :2].sum(1) ** 2,
        survive=delta[:, 0] ** 2,
        trade=delta[:, 2] ** 2,
        any=delta.sum(1) ** 2,
        four=delta.sum(1) ** 2 + (delta**2).sum(1),
    )


def main():
    z = data()
    d = observed(z)
    stuff = prepare(z, d)
    masks = {k: i for k, i in d["masks"].items() if k != "all"}
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        p = read(z, s, "chain", path)
        y = pair(z, d, p)[2]
        use = stuff if s == "strict" else dict(local=stuff["local"])
        pred = refit(z, d, use, s, p)
        main = errors(pred["local"], y)
        for name, a in pred.items():
            if name == "local":
                continue
            for k, l in errors(a, y).items():
                for scope, i in masks.items():
                    u, w = main[k][i], l[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=k,
                            ref=name,
                            n=len(i),
                            score=u.mean(),
                            base=w.mean(),
                            **stats[scope](w - u),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "spodumenerole.csv", index=False, float_format="%.10f")
    print(df.query("task=='before' and scope=='wounded' and ref=='general'").to_string(index=False))


if __name__ == "__main__":
    main()
