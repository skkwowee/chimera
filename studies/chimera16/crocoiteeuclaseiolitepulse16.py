"""Last 16 ticks of pre-contact demo events, ending one tick before damage.
No damage or responses at the trigger itself enter any input."""

import numpy as np
from crocoiteeuclaseioliterace16 import OUT, SEEDS, SPLITS, dataset, fit, torch
from crocoiteeuclaseioliteupdate16 import FRESH
from crocoitefeednet16 import events, sample

FILE = OUT / "crocoiteeuclaseiolitepulse-local.npz"
MODES = ("blank", "fire", "steps", "all", "shift", "old")


def main():
    torch.use_deterministic_algorithms(True)
    c = dataset()
    with np.load(FRESH) as a:
        c.update(dict(a))
    counter = events(sample())
    clock = (100 * c["rid"][:, None] + np.arange(10)) * 10**7 + c["t"][:, None]
    n = np.arange(len(clock))[:, None]
    live = c["live"]
    rotation = np.broadcast_to(np.arange(4), live.shape)
    for shift in (3, 2, 1):
        choice = (np.arange(4) + shift) % 4
        rotation = np.where(live & live[:, choice], choice, rotation)

    def build(mode):
        end = -17 if mode == "old" else -1
        fields = []
        for name in ("shot", "give", "take", "step"):
            count = counter(name, end - 16, end, clock)
            if mode == "blank" or (mode == "steps" and name != "step") or (mode == "fire" and name == "step"):
                count = count * 0
            a = count[n, c["mates"]]
            if mode == "shift":
                a = a[n, rotation]
            src = count[n, c["rival"][:, None]]
            dst = count[n, c["focal"][:, None]]
            fields.extend(
                [a > 0, np.minimum(a, 4) / 4, np.broadcast_to(src > 0, a.shape), np.broadcast_to(dst > 0, a.shape)]
            )
        return np.concatenate([c["x_lane"], np.stack(fields, -1) * live[..., None]], -1).astype("f")

    out = {}
    for mode in MODES:
        c["x_" + mode] = build(mode)
        for split in SPLITS:
            out[split + "_" + mode] = np.mean([fit(c, split, mode, seed) for seed in SEEDS], 0)
            print(mode, split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
