"""Prior cue, subsequent reorientation and personal shot. Spectator-only
descriptors, without an assumption about hearing, target or intention."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasejaspernet16 import DATA, OUT, RAY, SEEDS, SPLITS, compile_process, design, fit, predict, torch
from crocoitefeednet16 import degrees, events, sample

FILE = OUT / "crocoiteeuclasejasperreact-local.npz"
MODES = ("pad", "motion", "response", "wrong", "old", "sight", "audio")


def options(b):
    z = sample()
    s = b["s"]
    np.testing.assert_array_equal(z["off"][:5], [-32, -16, -8, -1, 0])
    np.testing.assert_array_equal(z["hs"][:4], [-16, -8, -1, 0])
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    perm = rotate(b["alive"])
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    row = np.arange(len(s))[:, None, None]
    x = z["x"][s, 1]
    line = z["view"][s, 0] * (x[:, :, 14, None] <= 0)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=-1)
    aim = np.stack([degrees(z["x"][s, k]) for k in (1, 2, 4)], -1)
    focus = np.exp(-aim / 18)
    gain = focus[..., 2] - focus[..., 0]
    arc = ((aim[..., 0] - aim[..., 2]) / 45).clip(-1, 1)
    shot = count("shot", -16, 0, clock) > 0
    respond = np.stack(
        [gain, arc, focus[..., 1] - focus[..., 0], np.broadcast_to(shot[:, :, None], gain.shape) * focus[..., 2]], -1
    )

    def build(mode):
        def pair(observer, source):
            if mode == "motion":
                return respond[row, observer, source]
            if mode == "pad":
                return np.zeros_like(respond[row, observer, source])
            donor = perm[:, source] if mode == "wrong" else source
            distance = dist[row, observer, donor]
            end = -48 if mode == "old" else -16

            def cue(name, scale):
                occurred = count(name, end - 24, end, clock) > 0
                return occurred[row, donor] * np.exp(-distance / scale)

            step = cue("step", 650)
            gun = cue("shot", 1600)
            seen = line[row, observer, donor] * (aim[row, observer, donor, 0] < 50)
            sound = np.maximum(step, gun)
            weight = seen if mode == "sight" else sound if mode == "audio" else np.maximum(seen, sound)
            return respond[row, observer, source] * weight[..., None]

        return np.concatenate([pair(i, j), pair(j, i)], -1).astype("f")

    return {m: build(m) for m in MODES}


def main():
    torch.use_deterministic_algorithms(True)
    call = compile_process()
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    base = b["x"]
    features = options(b)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, features[mode]], -1)
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
