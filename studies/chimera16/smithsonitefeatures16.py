"""Smithsonite. Features for each directed encounter.

Measured actions follow Aragonite. Add exposure of this exact pair
and competing lines from the other eight players. Swap projected
displacements, shift gaze timing or swap report bundles while leaving
current exposures and matchups in place. All rays and distance
features use only present or earlier poses. Spectator information.
"""

import numpy as np
from aragonitefeatures16 import A, B, blocks, degrees
from smithsonitebank16 import REV

BASE = ("state", "action", "gaze", "cover", "move", "reports")


def pack(v):
    return np.stack([v, v[:, REV]], -1).astype("f")


def support(q):
    # Other live players aiming at this target or this shooter.
    total = q.reshape(len(q), 2, 5, 5).sum(2).reshape(len(q), 10)
    rival = total[:, A // 5 * 5 + B % 5] - q
    return pack(rival.clip(min=0))


def features(z):
    for name, v in blocks(z):
        yield ("prior" if name == "lag" else name), v
    cur = z["x"][:, 0]
    aligned = np.exp(-degrees(cur)[:, A, B] / 12)
    loaded = (cur[:, A, 8] > 0) & (cur[:, A, 9] == 0) & (cur[:, A, 14] <= 0)
    flash = cur[:, A, 14] > 0

    def encode(v):
        aim = v * aligned
        return np.concatenate(
            [pack(v), pack(aim), pack(aim * loaded), support(v.astype("f")), support(aim * loaded), pack(v * flash)], 2
        )

    for k in ("front", "reverse", "shift", "lag", "short"):
        yield k, encode(z[k])
    yield "fan", np.concatenate([encode(z["fan_a"] | z["fan_b"]), pack(z["fan_a"]), pack(z["fan_b"])], 2)
    access = z["shooter"] | z["victim"]
    yield (
        "path",
        np.concatenate(
            [
                pack(z["short"]),
                pack(z["long"]),
                pack(z["fast"]),
                pack(z["shooter"]),
                pack(z["victim"]),
                pack(z["front"] & ~access),
                pack(z["veil"]),
                support(access.astype("f")),
            ],
            2,
        ),
    )
    yield "smokeless", encode(z["front"] | z["veil"])


def design(f, k):
    import torch

    keys = dict(action="wrong", gaze="rewind", reports="ear")

    def select(name):
        if name == "reports" and k == "old":
            return f["old"]
        if name == "reports" and k == "mute":
            return torch.zeros_like(f[name])
        if k == keys.get(name):
            return f["prior" if k == "rewind" else k]
        return f[name]

    base = [select(a) for a in BASE]
    motion = f[k] if k in ("reverse", "shift", "lag", "short", "smokeless") else f["front"]
    fan = f["fan"]
    extra = f["path"]
    if k in ("raw", "fan"):
        motion = torch.zeros_like(motion)
    if k in ("raw", "front"):
        fan = torch.zeros_like(fan)
    if k not in ("path", "plainpath"):
        extra = torch.zeros_like(extra)
    if k == "pair":
        # Erase rival support summaries in both added blocks.
        motion = motion.clone()
        fan = fan.clone()
        motion[:, :, 6:10] = 0
        fan[:, :, 6:10] = 0
    if k == "pooled":
        # Replace each edge by the target's total incoming and the
        # shooter's total incoming across the projected team, per direction.
        def pool(a):
            pair = a[:, :, :2] + a[:, :, 6:8]
            return torch.cat([pair, torch.zeros_like(a[:, :, 2:])], 2)

        motion = pool(motion)
        fan = pool(fan)
    return torch.cat([*base, motion, fan, extra], -1)
