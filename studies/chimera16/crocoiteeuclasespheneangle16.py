"""After a hypothetical kill compare the angle to each remaining rival."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import OUT, inputs, rotate
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoitefeednet16 import sample

FILE = OUT / "crocoiteeuclasespheneangle-local.npz"


def links():
    i = np.arange(50) // 5
    j = 5 * (1 - i // 5) + np.arange(50) % 5
    h = 5 * (i[:, None] // 5) + np.arange(5)
    return i, j, h, 5 * j[:, None] + h % 5, 5 * h + j[:, None] % 5


def main():
    b = inputs()
    z = sample()
    pos = z["x"][b["s"], 4, :, :3]
    i, j, h, reply, repeat = links()
    n = np.arange(len(pos))[:, None, None]
    ray = pos[:, h] - pos[:, j, None]
    dist = np.linalg.norm(ray, axis=-1)
    ray = ray / dist.clip(1)[..., None]
    first = ray[np.arange(len(pos))[:, None], np.arange(50), i % 5]
    angle = np.sqrt(np.clip((1 - (ray * first[:, :, None]).sum(-1)) * 0.5, 0, 1))
    perm = rotate(b["alive"])
    other = perm[n, h]
    wrong = angle[n, np.arange(50)[None, :, None], other % 5]
    live = b["mask"].reshape(len(pos), 50)
    valid = live[:, reply] & live[:, :, None] & (i[:, None] != h)
    out = dict(angle=angle, wrong=wrong, near=np.exp(-dist / 650))
    with np.load(CUE) as f:
        for mode in ("cover", "react", "old", "move", "fire", "steps", "hurt", "sight"):
            x = f[mode].reshape(len(pos), 50, -1)
            if mode == "cover":
                out["incoming"] = x[:, reply, 0] + 0.5 * x[:, reply, 1]
                out["outgoing"] = x[:, repeat, 0] + 0.5 * x[:, repeat, 1]
            else:
                out[mode] = x[:, reply, 1] - out["base"]
            if mode == "cover":
                out["base"] = x[:, reply, 1]
    for key, v in out.items():
        out[key] = (v * valid).astype("f")
        print(key, (out[key] > 0).sum())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
