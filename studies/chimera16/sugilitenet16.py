"""Sugilite. Which fights does objective access predict?

Append actor and opponent ranges, progress, site commitment, equipment
at the trigger death and objective timing to Iolite's survival-gated
hazards. Primary delayed untraded Brier vs zeroed additions under
matching width. Also compare exact previous model, reduced features,
incorrect teammate assignment, stop, reverse and item controls.
Forecasts use only observations through the read. Development only.
"""

import numpy as np
from gapfresh16 import rotate
from iolitelife16 import Gate
from iolitelife16 import path as previous
from iolitenet16 import OUT, SPLIT, load, prepare, read, store, target, tensor, torch, train
from sugilitebank16 import FILE

MAIN = ("route", "blank", "basic")
TEST = ("gate", "peer", "freeze", "reverse", "shift", "clock", "swap", "silent", "still", "alone")


def path(s, k):
    return OUT / f"sugilitenet-{s}-{k}-local.npz"


def add(z):
    with np.load(FILE) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def access(z, k):
    n = len(z["r"])
    pos = z["pos"][:, 2]
    live = pos[..., 5] > 0
    peer = rotate(live)
    row = np.arange(n)[:, None]
    post = z["post"][:, None]
    time = z["time"][:, None]
    age = z["age"][:, None]
    main = z["main"]
    alt = z["alt"]
    if k == "peer":
        main, alt = main[row, peer], alt[row, peer]
    if k == "swap":
        main, alt = np.where(post[..., None], main, alt), np.where(post[..., None], alt, main)
    it = z["items"]
    if k == "shift":
        it = it[row, peer]

    def features(distance):
        d = distance[:, :, 3]
        progress = (distance[:, :, [0, 1, 2, 4]] - d[..., None]) / 250
        if k in ("freeze", "basic"):
            progress *= 0
        if k == "reverse":
            progress *= -1
        reach = np.exp(-d / 700)
        ally = (reach * live).reshape(n, 2, 5).sum(2)
        same = ally.repeat(5, axis=1) - reach
        oppose = ally[:, ::-1].repeat(5, axis=1)
        return np.stack(
            [d.clip(0, 3000) / 1000, reach, d <= 600, same, oppose, *progress.clip(-1, 1).transpose(2, 0, 1)], -1
        )

    primary = features(main)
    other = features(alt) * (~post[..., None])
    a = main[:, :, 3]
    near = primary[:, :, 1]
    delay = np.where(post, 40 - age, 115 - time)
    late = np.exp(-delay.clip(min=0) / 12)
    kit = it[:, :, 3]
    carrier = it[:, :, 0]
    slack = (delay - a / 225 - np.where(post, np.where(kit, 5, 10), 3.2)).clip(-10, 25)
    global_ = np.stack(np.broadcast_arrays(post, late, delay / 100, age / 40), -1)
    role = np.stack([*it.transpose(2, 0, 1), slack / 15, near * late, near * carrier, near * kit], -1)
    if k in ("clock", "blank"):
        primary *= 0
        other *= 0
    if k in ("clock", "basic", "blank"):
        role *= 0
    if k == "blank":
        global_ *= 0
    a = np.concatenate([primary, other, role, np.broadcast_to(global_, (n, 10, 4))], -1)
    a = a.reshape(n, 2, 5, -1).astype("f") * live.reshape(n, 2, 5, 1)
    return a


def design(z, k, base):
    x, e = base if k not in ("silent", "still", "alone") else prepare(z, k)
    if k == "gate":
        return x, e
    a = tensor(access(z, k))
    v = a.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1)
    return torch.cat([x, a], -1), torch.cat([e[..., :-1], v, e[..., -1:]], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    y = target(z)
    x = prepare(z, "squad")
    for k in TEST[:1] + MAIN + TEST[1:]:
        args = (*design(z, k, x), y)
        for s in SPLIT if k in MAIN else ("strict",):
            q = train(args, z, s, k, Gate)
            if k == "gate":
                np.testing.assert_array_equal(np.rint(q * 65535), np.rint(read(z, s, k, previous) * 65535))
                print("prior exact", flush=True)
            else:
                store(z, path(s, k), q)


if __name__ == "__main__":
    main()
