"""Do the five-second directed forecasts change the round prediction?

Replace only the first pair distribution in focalprice's existing
continuation payoff. Exchange incidence, pairing and shooter direction
separately. In a second experiment fit logistic values for 17 joint
branches, controlling for the same state as the direct model. Compare
training reply frequencies with forecast replies and with an explicit
constraint against replying after a final elimination. Average over all
future possibilities at inference. Apply the previous near-site half
log-odds adjustment unchanged. No selection on observed future events.

Weight each series equally, each eligible round within a series equally
and each pause within that round equally. Resample development series
with predictions fixed. All comparisons are exploratory.
"""

import argparse

import numpy as np
import pandas as pd
from edgejoint16 import combine
from focalprice16 import forecast, parts, readout
from havenearly16 import fit_values
from havenvalue16 import aggregate, full, layout
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from islenet16 import KEYS, path
from order16 import weights
from scipy.special import expit, logit
from tidetail16 import intervals


def branch(pos, delay):
    return np.where(pos == 50, 0, 1 + pos // 25 + 2 * (delay >= 64))


def closed(z):
    # Each active shooter has exactly as many legal edges as there are
    # surviving opponents. After hitting the final one no reply can occur.
    return np.repeat(z["valid"].reshape(-1, 10, 5).sum(2) == 1, 5, axis=1)


def constrain(j, last):
    joint = j.copy()
    joint[:, :, :, 0] += joint[:, :, :, 1:].sum(3) * last[:, None]
    joint[:, :, :, 1:] *= ~last[:, None, :, None]
    np.testing.assert_allclose(joint.sum(3), j.sum(3), atol=1e-7)
    return joint


def build(split):
    with np.load(FILE) as f:
        z = {k: f[k] for k in ("pos", "delay", "valid", "r", "tick", "near", "reply")}
        train, test = f[split + "_train"], f[split + "_test"]
    use = test.any(0)
    with np.load(OUT / "passagegrid-local.npz") as t:
        np.testing.assert_array_equal(z["r"], t["r"])
        x, y = t["base"], t["win"]
    r = z["r"][use]
    with np.load(OUT / f"havenearly-{split}-local.npz") as t:
        np.testing.assert_array_equal(r, t["r"])
        np.testing.assert_array_equal(z["near"][use], t["near"])
        out = {k: t[k] for k in ("passage", "direct", "support", "gate_support", "boost_support")}
    v = readout(split)
    np.testing.assert_array_equal(r, v["r"])
    old = v["pressure"]
    price = v["values"]
    np.testing.assert_allclose(forecast(old, price), out["support"])
    first = branch(z["pos"][:, 0], z["delay"][:, 0])
    cat = np.where(first == 0, 0, 1 + 4 * (first - 1) + z["reply"])
    _, marks = layout()
    labels = np.eye(17)[cat]
    values = np.full((len(r), 17), np.nan)
    freq = np.full((len(r), 4, 4), np.nan)
    for step, (a, b) in enumerate(zip(train, test, strict=True)):
        idx = b[use]
        values[idx] = fit_values(x, y, labels, a, b, marks)
        count = labels[a, 1:].sum(0).reshape(4, 4) + 1
        freq[idx] = count / count.sum(1, keepdims=True)
        if step % 20 == 0:
            print(split, step, flush=True)
    last = closed(z)[use]

    def payoff(j):
        return (full(aggregate(j)) * values).sum(1)

    for key in KEYS:
        with np.load(path(split, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["tick"], z["tick"][use])
            q = f["q200"][:, 0].astype(float).sum(1)
            law = np.c_[q, 1 - q.sum(1)]
            assert law.min() >= -1e-6
            assert not (q[~z["valid"][use]] > 0).any()
            assert (price[:, :50][q > 0] > 0).all()
            out[key] = forecast(law, price)
            if key != "linked":
                continue
            j = f["detail"].astype(float)
            np.testing.assert_allclose(j.sum((1, 3)), q, atol=1e-6)
        p, pair, who = parts(law)
        o, links, direction = parts(old)
        for name, prob in dict(
            incidence=combine(p, links, direction),
            pairing=combine(o, pair, direction),
            shooter=combine(o, links, who),
            equal=combine(p, pair, np.full_like(who, 0.5)),
            reverse=combine(p, pair, 1 - who),
            original_rate=combine(o, pair, who),
        ).items():
            out[name] = forecast(prob, price)
        out["once"] = forecast(law, v["once"])
        out["blend"] = (out["support"] + out[key]) / 2
        joint = constrain(j, last)
        out["raw"] = payoff(j)
        out["sequence"] = payoff(joint)
        mean = aggregate(j).sum(2)
        out["flat"] = (full(mean[:, :, None] * freq) * values).sum(1)
        transfer = joint * old[:, None, :50, None] / q[:, None, :, None].clip(min=1e-30)
        np.testing.assert_allclose(transfer.sum((1, 3)), old[:, :50], atol=1e-7)
        out["transfer"] = payoff(transfer)

    def adjust(p):
        return expit(
            logit(out["passage"]) + 0.5 * (logit(p.clip(1e-8, 1 - 1e-8)) - logit(out["direct"].clip(1e-8, 1 - 1e-8)))
        )

    np.testing.assert_allclose(adjust(out["support"]), out["boost_support"])
    near = z["near"][use]
    for k in [
        *KEYS,
        "sequence",
        "flat",
        "transfer",
        "blend",
        "incidence",
        "shooter",
        "pairing",
        "original_rate",
        "equal",
        "once",
        "reverse",
    ]:
        out["boost_" + k] = adjust(out[k])
        out["gate_" + k] = np.where(near, out["boost_" + k], out["passage"])
    assert all(np.isfinite(p).all() for p in out.values())
    np.savez(OUT / f"islevalue-{split}-local.npz", r=r, near=near, **out)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(OUT / f"islevalue-{split}-local.npz") as f:
            z = dict(f)
        r = z.pop("r")
        near = z.pop("near")
        cases = [("direct", q) for q in ["support", "linked", "sequence", "passage"]]
        cases.extend((k, "linked") for k in ["support", "reverse", "equal", "once", *KEYS[1:]])
        cases.extend((k, "sequence") for k in ["support", "flat", "raw", "linked", "transfer"])
        cases.extend(("support", k) for k in ["incidence", "pairing", "shooter", "original_rate", "blend"])
        cases.extend(
            ("passage", k) for k in ["gate_support", "gate_linked", "gate_sequence", "boost_linked", "boost_sequence"]
        )
        cases.extend(("gate_support", k) for k in z if k.startswith("gate_") and k != "gate_support")
        for scope, m in dict(all=r >= 0, near=near).items():
            frame = d.iloc[r[m]]
            w = weights(frame) if scope == "all" else np.ones(m.sum()) / m.sum()
            y = frame.win.to_numpy()
            loss = {k: (v[m] - y) ** 2 for k, v in z.items()}
            gains = np.stack([loss[a] - loss[b] for a, b in cases], 1)
            ci = intervals(frame, w, gains)
            for i, (a, b) in enumerate(cases):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=a,
                        model=b,
                        n=len(y),
                        base=w @ loss[a],
                        brier=w @ loss[b],
                        gain=w @ gains[:, i],
                        **{k: v[i] for k, v in ci.items()},
                    )
                )
    result = pd.DataFrame(rows)
    print(result.query("split=='strict' and scope=='all'").iloc[:, :11].round(7).to_string(index=False))
    result.to_csv(OUT / "islevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for split in [opt.split] if opt.split else SPLITS:
            build(split)
    if not opt.split:
        score()
