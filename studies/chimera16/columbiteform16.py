"""Columbite. Can earlier surprises predict a later fight in the demo?

Development only. Keep the Tantalite five-second forecast fixed.
Observe completed rounds before updating. Average overlapping readings
within a round. Track predicted minus observed deaths by anonymous slot,
and use a separate earlier gun-damage credit relative to freeze gear.
No scores, coefficients or observations from this or later rounds of
a held demo enter its history. Training opponents are selected with
the same fold exclusions as the loss forecast. Side resets the record
at each half or overtime side block. Lag omits the preceding round.

Primary is side-specific net gun HP form against the unchanged round
price. Previous Ruby results motivate resetting and adjusting damage.
Use five neutral rounds and half of the estimated contrast as a logit
offset. Other comparisons exploratory, including the alternative that
tilts the held distribution over casualty counts. Compare rotating
histories across all five slots per side, carrying them over halftime, using past final
scores, and rewarding unexpectedly low deaths rather than HP. These
fixed small corrections are predictions, never player ratings.
"""

import numpy as np
import pandas as pd
from columbitebranch16 import DIFF, GAIN
from reefgrid16 import read as roster
from scipy.special import expit, logit
from smithsonitescore16 import OUT, development, gather, sample, subset
from tantaliteprice16 import BITS, groups, labels
from tantaliteset16 import FILE as TANT


def rounds(z, d):
    first = d.groupby(["series", "demo", "round"]).indices
    r = np.sort([min(v) for v in first.values()])
    frame = d.iloc[r]
    inv = pd.Index(r).get_indexer(z["r"])
    assert (inv >= 0).all()
    ids = roster()[r]
    code = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    rd = frame["round"].to_numpy()
    block = np.where(rd <= 24, (rd - 1) // 12, 2 + (rd - 25) // 3)
    past = (code[:, None] == code) & (rd[:, None] > rd)
    np.testing.assert_array_equal(past.sum(1), rd - 1)
    i, j = np.where(past)
    other = ids[j].argsort(1)[np.arange(len(i))[:, None], ids[i]]
    np.testing.assert_array_equal(ids[i], ids[j[:, None], other])
    modes = {"form": block[i] == block[j], "lag": (block[i] == block[j]) & (rd[i] > rd[j] + 1), "carry": rd[i] > rd[j]}

    def previous(val, mode="form"):
        h = modes[mode]
        out = np.zeros_like(val, dtype=float)
        np.add.at(out, i[h], val[j[h, None], other[h]])
        n = np.bincount(i[h], minlength=len(r))
        return out[inv] / (5 + n[inv, None])

    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    rr, _, a, b, gun, kind, hp = e.T
    mask = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (kind == 0) & (gun == 1) & (hp > 0)
    row = pd.Index(r).get_indexer(rr[mask])
    assert (row >= 0).all()
    net = np.zeros((len(r), 10))
    np.add.at(net, (row, a[mask]), hp[mask] / 100)
    np.add.at(net, (row, b[mask]), -hp[mask] / 100)
    np.testing.assert_allclose(net.sum(1), 0, atol=1.0e-9)
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0].astype(float)
    gear = buy[:, :, 2] / 5000
    own = gear.reshape(-1, 2, 5).mean(2).repeat(5, 1)
    opp = np.roll(own, 5, axis=1)
    basis = np.stack(
        [
            np.ones_like(gear),
            np.broadcast_to(np.arange(10) < 5, gear.shape),
            gear,
            gear**2,
            own,
            opp,
            own * opp,
            gear * opp,
            buy[:, :, 12:16].sum(2) > 0,
            buy[:, :, 12],
        ],
        2,
    )
    # Sequential audit of identities and block resets on all development rounds.
    check = np.zeros_like(net)
    for c in np.unique(code):
        hist = np.zeros(10)
        for h in np.flatnonzero(code == c)[np.argsort(rd[code == c])]:
            if rd[h] in (1, 13) or (rd[h] >= 25 and (rd[h] - 25) % 3 == 0):
                hist.fill(0)
                n = 0
            check[h] = hist[ids[h]] / (5 + n)
            hist[ids[h]] += net[h]
            n += 1
    np.testing.assert_allclose(check[inv], previous(net), atol=1.0e-8)
    return r, inv, previous, net, basis


def main():
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]]
    r, inv, previous, net, basis = rounds(z, d)
    idx, _ = labels(z)
    cv = dict(groups(d, dict(r=r, frame=d.iloc[r])))
    rows = []
    live = z["live"]
    others = np.roll(np.arange(10).reshape(2, 5), 1, axis=1).ravel()
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)

    def team(u):
        return (u * sign).sum(1) / 5

    def alive(u):
        w = live.reshape(-1, 2, 5)
        val = (u.reshape(-1, 2, 5) * w).sum(2) / w.sum(2)
        return val[:, 0] - val[:, 1]

    def aggregate(u):
        out = np.zeros_like(net)
        np.add.at(out, inv, u)
        return out / np.bincount(inv, minlength=len(out))[:, None].clip(1)

    scores = previous((2.0 * d.win.to_numpy()[r, None] - 1) * sign)
    record = {k: z[k] for k in ("r", "tick")}
    for s, (train, test) in cv.items():
        q = gather(TANT, z, s)["joint"]
        memory = {k: np.zeros_like(live, dtype=float) for k in ("form", "lag", "carry")}
        for tr, te in zip(train, test, strict=True):
            a = basis[tr].reshape(-1, basis.shape[2])
            beta = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 5, a.T @ net[tr].ravel())
            residual = net - basis @ beta
            for k in memory:
                v = previous(residual, k)
                memory[k][te[inv]] = v[te[inv]]
        surprise = previous(aggregate(q[:, 36:46] - BITS[idx]))
        person = memory["form"]
        base = team(person)
        offsets = {
            "form": base,
            "lag": team(memory["lag"]),
            "carry": team(memory["carry"]),
            "reverse": -base,
            "half": 0.5 * base,
            "double": 2 * base,
            "surviving": alive(person),
            "rotate": alive(person[:, others]),
            "victory": team(scores) * 0.25,
            "raw": team(previous(net)),
            "surprise": team(surprise) * 2,
            "both": base + team(surprise),
            "adjusted": base - 0.25 * team(scores),
            "personal": alive(person) - base,
            "reverse_personal": 2 * base - alive(person),
            "lag_survivor": alive(memory["lag"]),
            "fixed": base * 0,
        }
        win = {k: expit(logit(q[:, 71].clip(1.0e-7, 1 - 1.0e-7)) + 0.5 * v) for k, v in offsets.items()}
        np.testing.assert_allclose(win["fixed"], q[:, 71], atol=2.0e-7)
        gain = {}
        for k, v in offsets.items():
            p = q[:, :36] * np.exp(0.25 * v[:, None] * DIFF)
            gain[k] = (p @ np.eye(3)[np.sign(DIFF) + 1]) / p.sum(1, keepdims=True)
        record.update({s + "_" + k: v for k, v in win.items()})
        print(s, {k: round(((p - z["win"]) ** 2).mean(), 7) for k, p in win.items()}, flush=True)
        for tag, mask in [
            ("all", np.ones(len(inv), bool)),
            ("early", frame["round"].to_numpy() <= 12),
            ("later", frame["round"].to_numpy() > 12),
        ]:
            subset(rows, z, frame, s, mask, tag, "win", z["win"], win, ["form", "surviving"])
            subset(rows, z, frame, s, mask, tag, "gain", GAIN[idx], gain, ["form"])
    np.savez_compressed(OUT / "columbiteform-history-local.npz", **record)
    pd.DataFrame(rows).to_csv(OUT / "columbiteform.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
