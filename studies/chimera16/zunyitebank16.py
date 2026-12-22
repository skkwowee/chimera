"""Zunyite. Find the next distinct shooter after a unique starter.

A shot at the first action identifies the starter. Among all nine
others take the earliest shooter within 96 ticks from that action
and 320 from the pause. Resolve ties at either stage to no unique
pair. A shot anywhere suffices. Credit HP and kills only if the
follower delivers the first such event at or after their own shot.
An ally joins the starter, an opponent replies. Neither is evidence
of a reaction or a common target. Development only.
"""

import numpy as np
from cerussitephase16 import flow
from lazulitescore16 import OUT, setup
from perovskitebank16 import read as shots

FILE = OUT / "zunyitebank-labels-local.npz"
BINS = (15, 63, 127, 320)
TASK = (
    "starter",
    "next",
    "quiet",
    "ally",
    "rival",
    "hit",
    "kill",
    "gain",
    "survives",
    "trade",
    "counter",
    "quiet_ally",
)


def build():
    _, b, u, _, use = setup()
    z = shots(b)
    first = z["starter"]
    tick = b["action"]
    other = np.where(first, 999, z["first"])
    lag = other.min(1)
    active = first.any(1) & (lag <= 320) & (lag <= tick + 96)
    selected = (other == lag[:, None]) & active[:, None]
    tie = selected.sum(1) > 1
    nxt = selected & ~tie[:, None]
    valid = nxt.any(1)
    sid = first.argmax(1)
    slot = np.arange(10)
    assert (tick[valid] < lag[valid]).all()
    assert not (nxt & ~b["live"]).any()
    assert not (nxt & first).any()
    late = tick[:, None] >= 64
    ally = nxt & ((sid[:, None] // 5) == (slot // 5))
    rival = nxt & ~ally
    f = flow(b)
    hit = nxt & f["hit"].reshape(-1, 10, 5).any(2) & (f["first"] >= lag)[:, None]
    kill = nxt & (slot == b["a"][:, None]) & (b["lag"] >= lag)[:, None]
    gain = kill & b["y"][..., 3].any(1)[:, None]
    live = kill & b["y"][..., 1].any(1)[:, None]
    trade = kill & b["y"][..., 2].any(1)[:, None]
    counter = kill & (b["v"] == sid)[:, None]
    assert not (counter & ~rival).any()
    y = np.stack([first, nxt, nxt & late, ally, rival, hit, kill, gain, live, trade, counter, ally & late], -1)
    print("ties", tie.sum(), "targets", TASK)
    for key, mask in [("all", use["all"]), ("first", use["first"]), ("lull", z["age"].min(1) >= 16)]:
        print(key, mask.sum(), y[mask].sum((0, 1)))
    for key, role in [("ally", ally), ("rival", rival)]:
        print(
            key,
            "hit,kill,alive,gain,win",
            (role & hit).sum(),
            (role & kill).sum(),
            (role & (b["d"] > 320)).sum(),
            (role & ((1 - 2 * (slot // 5)) * b["gap"][:, None] > 0)).sum(),
            (role & ((slot < 5) == b["win_t"][:, None])).sum(),
        )
    return dict(u=u, y=y, sid=np.where(first.any(1), sid, 10), lag=np.where(valid, lag, 999), tie=tie)


def read(b):
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["u"], b["u"])
        return dict(f)


if __name__ == "__main__":
    np.savez_compressed(FILE, **build())
