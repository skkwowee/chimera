"""Danger to each side outside a hypothesized first duel, from the cutoff.

Each of 50 columns here indexes the member of the team whose *other*
players are at risk, then their rival. This need not be the firing
direction. Split hazards into the rival attacking a second player and
a separate opponent attacking a second player. A rotation relabels the
duel within each living team and preserves all team-level opportunities.
"""

import numpy as np
import pandas as pd
from commitwave16 import data
from costgrid16 import read
from firstrike16 import I, J
from history16 import OUT

BACK = J * 5 + I % 5


def targets(t):
    # Count any teammate lost between the first hit tick and +2 seconds.
    # Exclude utility losses strictly before the hit from this outcome.
    when = t["when"]
    fell = (when >= t["time"][:, None]) & (when <= t["time"][:, None] + 128) & t["hit"][:, None]
    count = fell.reshape(len(fell), 2, 5).sum(2)
    return count[:, I // 5] - fell[:, I]


def load():
    with np.load(OUT / "cascadegrid-local.npz") as f:
        return dict(f)


def main():
    t = read()
    g, _ = data()
    r = t["r"]
    np.testing.assert_array_equal(r, g["r"])
    n = len(r)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        x, cue, v, line, motion = [f[k] for k in ("state", "cue", "valid", "side", "forward")]
    np.testing.assert_array_equal(I[BACK], J)
    np.testing.assert_array_equal(J[BACK], I)
    near = x[:, :, 0]
    aim = x[:, :, 2]
    ready = x[:, :, 16]
    sight = x[:, :, 9]
    approach = np.maximum(motion[:, :, 0], line[:, :, :2].max(2))
    fire = cue[:, :, 0]
    # Who can plausibly hit a new player? Keep components separately.
    activity = (0.2 + 0.8 * aim) * (0.3 + 0.7 * ready)
    danger = (0.1 * v + 0.5 * near + 0.4 * np.maximum(sight, approach)) * activity
    danger *= 1.5 - 0.5 * x[:, :, 19]
    proximity = near * (0.15 + 0.85 * aim)
    sound = near * (fire + cue[:, :, 9]) * aim
    # Normalize incoming columns to target first, threat second.
    z = np.stack([near, proximity, sight * activity, approach * activity, sound, danger], axis=2)[:, BACK]
    assert (z[~v] == 0).all()
    whole = np.repeat(z.reshape(n, 2, 25, -1).max(2), 25, axis=1)
    direct = np.concatenate([whole, np.repeat(z.reshape(n, 2, 25, -1).sum(2), 25, axis=1)], axis=2)
    # Summarize disjoint 4x4 and same-opponent 4x1 candidate links.
    blocks = np.empty((n, 50, 16), dtype="f")
    for k, (p, q) in enumerate(zip(I, J, strict=True)):
        same = (p // 5 == I // 5) & (p != I) & (q == J)
        diff = (p // 5 == I // 5) & (p != I) & (q != J)
        assert same.sum() == 4 and diff.sum() == 16
        a, b = z[:, same], z[:, diff]
        # Rival exposed to a covering teammate and rival's own danger.
        counter = danger[:, same]
        blocks[:, k] = np.c_[
            a.max(1), b.max(1), a[:, :, 5].sum(1), b[:, :, 5].sum(1), counter.max(1), (a[:, :, 5] * counter).max(1)
        ]
    ix = np.arange(n)[:, None]
    swap = 5 * g["peer"][:, I] + g["peer"][:, J] % 5
    assert v[ix, swap][v].all()
    wrong = blocks[ix, swap]
    np.testing.assert_allclose(
        (wrong * v[:, :, None]).sum(1, dtype=float), (blocks * v[:, :, None]).sum(1, dtype=float), atol=1e-10
    )
    count = g["live"].reshape(n, 2, 5).sum(2)
    possible = count[:, I // 5] > 1
    base = np.stack(
        np.broadcast_arrays(
            I < 5,
            count[:, I // 5],
            count[:, J // 5],
            g["clock"][:, None] / 100,
            *[f[:, I] for f in [g["health"], g["gear"]]],
            *[f[:, J] for f in [g["health"], g["gear"]]],
            *[
                f.reshape(n, 2, 5).sum(2)[:, s]
                for f in [g["health"] * g["live"], g["gear"] * g["live"]]
                for s in [I // 5, J // 5]
            ],
        ),
        axis=2,
    ).astype("f")
    np.savez(OUT / "cascadegrid-local.npz", r=r, base=base, pool=direct, duel=blocks, wrong=wrong, possible=possible)
    loss = targets(t)
    assert not (loss[v & ~possible] > 0).any()
    i, k = np.nonzero(t["mass"])
    w = t["mass"][i, k]
    rows = []
    for role, key in [("shooter", k), ("target", BACK[k])]:
        for code in [-1, 0, 1, 2, 3]:
            keep = (t["code"][i, k] == code) if code >= 0 else i >= 0
            a, b = loss[i, key], loss[i, BACK[key]]
            rows.append(
                dict(
                    role=role,
                    fate=code,
                    clocks=w[keep].sum(),
                    extra_loss=w[keep] @ (a[keep] > 0),
                    two_extra=w[keep] @ (a[keep] >= 2),
                    both_sides=w[keep] @ ((a[keep] > 0) & (b[keep] > 0)),
                    rotated=w[keep] @ (key[keep] != swap[i, key][keep]),
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "cascadegrid.csv", index=False)


if __name__ == "__main__":
    main()
