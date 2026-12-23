"""Three-snapshot attacker, target and potential covering ally, with paired controls."""

import numpy as np
from crocoiteeuclasequilldata16 import events
from crocoiteeuclasereedturn16 import angles, rotate
from crocoiteeuclasetalcnet16 import cache, load, local, path


def main():
    b, z, _, _ = load()
    s = b["s"]
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("data")) as f:
        bank = dict(f)
    live = a["live"]
    i = np.arange(10)
    ally = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 == i // 5) & (i[:, None] != i)
    enemy = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    row = np.arange(len(s))[:, None]
    rot = rotate(live)
    out = {}
    for h in (0, 32):

        def pose(t):
            n = np.searchsorted(z["off"], t)
            assert z["hs"][n - 1] == z["off"][n] == t
            x = z["x"][s, n]
            sight = z["view"][s, n - 1] & enemy
            return x, sight, angles(x, x[:, :, 3:5]) * sight

        first, r0, p0 = pose(h - 16)
        mid, r1, p1 = pose(h - 8)
        end, r2, p2 = pose(h)
        # The -8 sample is absent on a handful of second-half trajectories.
        # Substitute prior observed state for a missing live slot.
        missing = live & (mid[:, :, 5] <= 0)
        print(h, missing[a[str(h) + "_valid"]].sum())
        invalid = missing[:, :, None] | missing[:, None, :]
        p1 = np.where(invalid, p0, p1)
        r1 = np.where(invalid, r0, r1)
        mid = np.where(missing[:, :, None], first, mid)
        speed = np.linalg.norm(end[:, :, :2] - mid[:, :, :2], axis=2) / np.where(missing, 64, 32)
        speed = speed.clip(0, 1.5)
        distance = np.linalg.norm(end[:, :, None, :3] - end[:, None, :, :3], axis=3)
        near = np.exp(-distance / 700) * enemy
        dose = (bank[str(h) + "_remain"] / 2).clip(0, 1)
        # Rows are observers, columns are candidate enemies.
        fire = count("shot", h - 8, h) > 0
        cue = count("shot", h - 24, h - 8) > 0
        step = count("step", h - 24, h - 8) > 0
        damage = count("give", h - 24, h - 8) > 0
        new = (angles(end, end[:, :, 3:5]) - angles(end, mid[:, :, 3:5])).clip(0, 1) * enemy
        old = (angles(mid, mid[:, :, 3:5]) - angles(mid, first[:, :, 3:5])).clip(0, 1) * enemy

        def pairs(m):
            return [m.max(1), m.max(2)]

        motion = [speed, *pairs(near * speed[:, :, None]), *pairs(p2 * speed[:, :, None])]
        temporal = []
        for v in (np.minimum(p2, np.minimum(p0, p1)), p2 * (~r1), p1 * (~r2), new * r2, new * old * near):
            temporal.extend(pairs(v))
        for tag in ("real", "wrong", "stale", "reverse", "noaudio"):
            due = p2 * (1 - dose[:, :, None])
            rival = (due.transpose(0, 2, 1) + 0.3 * near + 0.25 * due).argmax(2)
            threat = due.transpose(0, 2, 1)[row, i, rival]
            j = rot[row, rival] if tag == "wrong" else rival
            help = due.transpose(0, 2, 1)[row, j] * ally
            danger = due[row, j] * ally
            support = help.max(2)
            change = old if tag == "reverse" else new
            linked = (change * r2).transpose(0, 2, 1)[row, j] * ally
            focus = linked.max(2)
            parts = [
                support,
                threat * support,
                danger.max(2),
                focus,
                focus * threat,
                (help * fire[:, None]).max(2),
                threat * fire[row, j],
            ]
            if tag != "noaudio":
                for key, flag in [("shot", cue), ("step", step), ("give", damage)]:
                    if tag == "wrong":
                        flag = flag[row, rot]
                    if tag == "stale":
                        flag = count(key, h - 56, h - 40) > 0
                    src = near * flag[:, None, :]
                    parts.extend([src.max(2), (src * change).max(2), (src * change * r2).max(1)])
            out[f"{h}_{tag}"] = np.stack(parts, 2).astype("f")
        out[f"{h}_speed"] = np.stack(motion, 2).astype("f")
        out[f"{h}_history"] = np.stack(temporal, 2).astype("f")
    np.savez(cache("graph"), **out)


if __name__ == "__main__":
    main()
