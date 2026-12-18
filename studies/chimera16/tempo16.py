"""Separate steps from nonstep activity, movement and the timing of stopping."""

import numpy as np
from history16 import OUT
from noiseorder16 import evaluate, main, make, past
from social16 import peer_index


def builder(h, state, full):
    gun, cues = make(h)
    base = np.c_[past(h, state, full)["history"], gun, cues["range"], cues["response"]]
    ev = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, :, 0] > 0

    def count(x):
        return x.reshape(len(h), -1, 2, 5).sum(3).mean(1) / 5

    steps = count(ev[..., 1])
    other = count(ev[..., 0])
    x = h[:, -5:]
    live = x[..., 5] > 0
    speed = 2 * np.linalg.norm(np.diff(x[..., :2], axis=1), axis=3)
    active = live[:, 1:]
    walk = x[:, 1:, :, 10] > 0
    air = x[..., 12] > 0
    running = (speed >= 140) & active & ~walk
    motion = np.c_[
        base,
        count(running),
        count(walk & active),
        count((speed < 30) & active),
        count(air[:, 1:] & active),
        count(air[:, :-1] & ~air[:, 1:] & active),
    ]
    both = np.c_[motion, other, steps]
    onset = ev[:, :-1, :, 1] & ~ev[:, 1:, :, 1] & active[:, 1:]
    moving = running[:, :-1] & active[:, 1:]
    slowed = speed[:, 1:] < 100
    peer = peer_index(active[:, 1:].reshape(-1, 10)).reshape(onset.shape)
    swapped = np.take_along_axis(onset, peer, axis=2)
    np.testing.assert_array_equal(onset.sum(2), swapped.sum(2))
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -3:]
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    contact = (view & enemy).any(3)
    common = np.c_[both, count(onset), count(moving & slowed), count(contact & active[:, 1:])]

    def aligned(flag):
        return np.c_[common, count(flag & slowed), count(flag & walk[:, 1:]), count(flag & contact)]

    return dict(
        steps=np.c_[base, steps],
        other=np.c_[base, other],
        motion=motion,
        both=both,
        common=common,
        actual=aligned(onset),
        swap=aligned(swapped),
    )


if __name__ == "__main__":
    main(builder, "tempo")
    for split in ("teams", "maps"):
        path = OUT / f"tempo-{split}-local.npz"
        prob = dict(np.load(path))
        prob["gun"] = np.load(OUT / f"noiseorder-{split}-local.npz")["response"]
        prob["sounds"] = np.load(OUT / f"steporder-{split}-local.npz")["activity"]
        np.savez(path, **prob)
    evaluate(
        "tempo",
        [
            ("gun", "steps"),
            ("gun", "other"),
            ("steps", "sounds"),
            ("other", "sounds"),
            ("gun", "motion"),
            ("motion", "both"),
            ("sounds", "both"),
            ("both", "common"),
            ("common", "actual"),
            ("swap", "actual"),
            ("counts", "motion"),
            ("counts", "actual"),
        ],
    )
