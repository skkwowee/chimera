"""Which ready teammate could answer the same threat?

Represent the potential path from an opposing shooter to a player,
then from an ally back to that specific opponent. Only summarize
geometry and cues at or before a regular preplant pause. Near-future
lines are static ray tests extrapolated from past velocity with the
current smoke and impairment proxies. An available ray never implies
that a player saw the opponent. Step candidates use the recorded
radius, retaining only the latest report per emitter per half second.
Gunfire is counted by source regardless of audibility. No awareness
or causal interpretation. Development games only.

Contrast physical line changes to reverse motion and rotate opponents
within each side before linking helper to threat. Preserve marginal
helper opportunities and individual exposure. Lag replaces the
half-second cue-to-turn interval with the one ending one second ago.
It keeps today's geometry and actors fixed. Peer changes the responding
player within a team. Neither alters the original Quay features.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from gapvoice16 import steps
from history16 import DEST, OUT, development
from islegrid16 import FILE as EDGES
from islegrid16 import I, J
from oaknet16 import read

FILE = OUT / "reedcover-local.npz"


def build(z, h):
    r = z["r"]
    n = len(r)
    live = z["live"]
    peer = rotate(live)
    ix = np.arange(n)[:, None, None]
    with np.load(EDGES) as f:
        np.testing.assert_array_equal(r, f["r"])
        edge = f["base"]
        valid = live[:, I] & live[:, J]
        np.testing.assert_array_equal(valid, f["valid"])
        weapon = f["weapon"]
        front = f["front"]
        back = f["back"]
        assert not edge[~valid].any()
    with np.load(OUT / "pastview-local.npz") as f:
        possible = f["possible"][r, -4:]
        viewed = possible[:, -1, I, J]
        np.testing.assert_array_equal(viewed & valid, edge[:, :, 9])
    with np.load(OUT / "fireclock-local.npz") as f:
        shots = f["counts"][r, -4:]
    events = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]
    audible = steps(h, r, events) > 0
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -4:]
    assert hit.ndim == 4
    goal = z["carrier"][:, J]

    def join(*x):
        v = np.stack([a.reshape(n, 10, 5).max(2) for a in x], 2)
        return v.astype("f") * live[:, :, None]

    # Decompose each I->J relation. Fast shooting-ready and alignment
    # estimates are used only to form opportunity scores, not probabilities.
    aim = edge[:, :, 2]
    narrow = edge[:, :, 27]
    center = edge[:, :, 28]
    ready = edge[:, :, 16]
    available = weapon[:, :, 10]
    wait = weapon[:, :, 9]
    rev = J * 5 + I % 5
    cap = ready * (0.55 + 0.45 * available) * (0.15 + 0.35 * aim + 0.30 * narrow + 0.2 * center)
    now = cap * viewed

    def lane(q):
        return np.maximum(now, cap * np.maximum(0.7 * q[:, :, 0], 0.5 * q[:, :, 1])) * valid

    access = lane(front)
    incoming = access[:, rev]
    priority = join(
        now,
        now[:, rev],
        narrow,
        center,
        available,
        wait,
        ready * wait,
        aim * viewed,
        aim * edge[:, :, 15],
        edge[:, :, 24],
        goal * now,
        goal * incoming,
    )

    def cover(line, wrong=False):
        # row=protected player, column=opponent, helper on same team
        # as protected player. Sorting avoids a fourth player dimension.
        values = line.reshape(n, 2, 5, 5)
        best = values.max(2, keepdims=True)
        second = np.partition(values, 3, axis=2)[:, :, 3:4, :]
        help_ = np.where(values == best, second, best).reshape(n, 10, 5)
        if wrong:
            targets = peer[:, J].reshape(n, 10, 5) % 5
            help_ = help_[ix, np.arange(10)[None, :, None], targets]
        help_ = help_.reshape(n, 50) * valid
        danger = line[:, rev]
        return join(
            line,
            danger,
            line * goal,
            danger * goal,
            help_,
            help_ * danger,
            danger * (1 - help_),
            help_ * line,
            help_ * (1 - line) * danger,
            help_ * viewed,
            help_ * danger * z["carrier"][:, I],
            help_ * danger * edge[:, :, 0],
        )

    def response(k):
        prev = degrees(h[r, k - 1])[:, I, J]
        theta = degrees(h[r, k])[:, I, J]
        turn = np.exp(-theta / 20) - np.exp(-prev / 20)
        # Cues from the half second ending before the response.
        sound = audible[:, k - 1, J, I] & valid
        fire = (shots[:, k - 1, J] > 0) & valid
        seen = possible[:, k - 1, I, J] & valid
        pain = (hit[:, k - 1, J, I] > 0) & valid
        anycue = sound | fire | seen | pain
        closer = turn.clip(min=0)
        wider = (-turn).clip(min=0)
        return join(
            *(q * v for q in [sound, fire, seen, pain] for v in [1.0, closer, wider, access]),
            anycue * incoming,
            anycue * now,
            anycue * closer * goal,
            anycue * wider * incoming,
        )

    react = response(-1)
    support = cover(access)
    rotated = cover(access, True)
    np.testing.assert_array_equal(support[:, :, :5], rotated[:, :, :5])
    blocks = dict(
        priority=priority,
        cover=support,
        wrong=rotated,
        reverse=cover(lane(back)),
        action=react,
        lag=response(-3),
        peer=react[np.arange(n)[:, None], peer] * live[:, :, None],
    )
    for v in blocks.values():
        assert np.isfinite(v).all() and not v[~live].any()
    return blocks


def main():
    z = read()
    d, h = development()[:2]
    b = build(z, h)
    np.savez(FILE, r=z["r"], **b)
    rows = []
    for name, k in [("all", np.arange(len(z["r"]))), *d.iloc[z["r"]].groupby("map").indices.items()]:
        v = b["cover"][k]
        a = b["action"][k]
        rows.append(
            dict(
                map=name,
                pauses=len(k),
                live=z["live"][k].sum(),
                danger=(v[:, :, 1] > 0).sum(),
                supported=(v[:, :, 5] > 0).sum(),
                misaligned=(b["wrong"][k, :, 5] > 0).sum(),
                prior_step=(a[:, :, 0] > 0).sum(),
                step_closer=(a[:, :, 1] > 0).sum(),
                prior_shot=(a[:, :, 4] > 0).sum(),
                prior_contact=(a[:, :, 8] > 0).sum(),
                prior_damage=(a[:, :, 12] > 0).sum(),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "reedcover.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
