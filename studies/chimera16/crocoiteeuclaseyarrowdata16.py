"""Compare prior demo cues to later changes of heading for the same two slots."""

import numpy as np
from crocoiteeuclasexylemdata16 import G, V, events, follow, local, rotate
from crocoiteeuclaseyarrownet16 import load, prev, store


def main():
    b, z, _, _ = load()
    s = b["s"]
    live = b["alive"]
    row = np.arange(len(s))[:, None]
    rot = rotate(live)
    count = events(dict(r=z["r"][s], t=z["t"][s]))

    def frame(t):
        n = np.searchsorted(z["off"], t)
        assert z["hs"][n - 1] == t == z["off"][n]
        return z["x"][s, n], z["view"][s, n - 1], z["veil"][s, n - 1]

    _, r0, _ = frame(0)
    before, r16, smoke = frame(16)
    end, r32, _ = frame(32)
    with np.load(local("data")) as f:
        flash = 1 - (f["32_remain"] / 2).clip(0, 1)
        past = 1 - (f["16_remain"] / 2).clip(0, 1)
    with np.load(prev("data")) as f:
        mask = f["mask"]
    gain = follow(end, before, end[:, :, 3:5]) - follow(end, before, before[:, :, 3:5])
    near = np.exp(-np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3) / 850)
    visible = r16 * (follow(before, before, before[:, :, 3:5]) > np.exp(-52 / 22)) * past[:, :, None]
    ally = (np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5) & ~np.eye(10, dtype=bool)
    shared = (ally.astype(float) @ visible).clip(0, 1) * (1 - visible)
    delta = (
        np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=3)
        - np.linalg.norm(end[:, :, None, :3] - end[:, None, :, :3], axis=3)
    ) / 64

    def pair(*xs):
        return np.stack([v[:, a, b] for v in xs for a, b in ((G, V), (V, G))], 2).astype("f") * mask[:, :, None]

    norm = flash[:, :, None] * near
    turn = gain.clip(0) * norm
    away = (-gain).clip(0) * norm
    out = dict(
        geometry=pair(turn, away, visible, shared, smoke, r0, r16, delta.clip(-2, 2), r32 & ~r16),
        vision=pair(turn * visible, turn * shared, away * visible, turn * smoke),
    )
    for cue in ("step", "shot", "give", "take"):
        early = count(cue, 0, 16) > 0
        late = count(cue, 16, 32) > 0
        for tag, e in (("early", early), ("late", late), ("wrong", early[row, rot])):
            evt = e[:, None, :]
            out[tag + cue] = pair(norm * evt, turn * evt, away * evt, turn * evt * ~r16)
    print(len(mask), out["geometry"].shape)
    np.savez(store("data"), **out)


if __name__ == "__main__":
    main()
