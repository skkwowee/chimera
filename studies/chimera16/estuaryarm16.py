"""Do the actual weapon, burst and deployment clocks matter at injury?

Use estuarynet16 with identical network width, seeds, minibatches and
epochs. Add current weapon family, freeze-end loadout, observed weapon
transitions, firing counts, attack lock and recoil proxies. Blank zeros
all additions. Family retains weapon and freeze economy, without timers
or dynamics. Peer reassigns dynamics among living teammates. The
per-weapon cooldown can be bypassed by switching guns, so a positive
time never forces a zero kill forecast. No claim about causal benefit.
"""

import argparse

import numpy as np
import torch
from estuarynet16 import POINTS, SPLITS, file, train
from estuaryscore16 import report
from gapfresh16 import rotate
from history16 import OUT

KEYS = ("mechanics", "blank", "family", "peer")


def features(z):
    with np.load(OUT / "estuarygun-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        np.testing.assert_array_equal(z["tick"], f["tick"])
        x, gun, load, delay, buy = [f[k] for k in ("x", "items", "loaded", "wait", "buy")]
    live = z["live"]
    now = x[:, -1]
    clean = np.nan_to_num(now)
    lock = np.maximum(0, clean[:, :, 3] / 2 - 64 * clean[:, :, 0]).clip(max=96)
    switch = np.maximum(0, 64 * (clean[:, :, 4] - clean[:, :, 0])).clip(max=96)
    burst = clean[:, :, 1].clip(0, 12)
    move = clean[:, :, 7].clip(0, 1)
    spread = clean[:, :, 2].clip(0, 1)
    reload = clean[:, :, 9] > 0
    changed = now[:, :, -1] != x[:, 0, :, -1]
    active = load * (delay == 0)
    cost = buy / 5000
    gear = clean[:, :, 12] / 5000
    categories = [
        ["awp"],
        ["ssg 08", "aug"],
        ["ak-47"],
        ["m4a1-s", "m4a4"],
        ["famas", "galil ar"],
        ["desert eagle"],
        ["usp-s", "glock-18", "p2000", "p250", "cz75-auto", "five-seven", "tec-9", "dual berettas"],
        ["mp9", "mac-10", "mp7", "mag-7", "nova", "xm1014"],
    ]
    general = [np.isin(gun, c) for c in categories]
    identity = np.stack([*general, cost, gear - cost, load], axis=-1)
    dynamics = np.stack(
        [
            lock / 64,
            switch / 64,
            delay / 64,
            active,
            load & (delay > 16),
            changed,
            changed & load,
            burst / 10,
            move,
            spread,
            reload,
            clean[:, :, 5].clip(0, 10) / 10,
            (clean[:, :, 8] <= 3) & load,
            (burst > x[:, 0, :, 1]),
            (burst > 0) * active,
        ],
        axis=-1,
    )
    peer = np.take_along_axis(dynamics, rotate(live)[:, :, None], axis=1)
    return identity, dynamics, peer


def run(splits, keys):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(OUT / "estuarybank-local.npz") as f:
        z = dict(f)
    original = z["trade"]
    fixed, dynamics, peer = features(z)
    for split in splits:
        for k in keys:
            dyn = (peer if k == "peer" else dynamics) * (k not in ["blank", "family"])
            v = np.concatenate([fixed * (k != "blank"), dyn], axis=2)
            z["trade"] = np.concatenate([original, (v * z["live"][:, :, None]).astype("f")], axis=2)
            train(z, split, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if not args.score:
        run([args.split] if args.split else SPLITS, KEYS)
    if not args.split:
        report(file, KEYS, POINTS, "estuaryarm")
