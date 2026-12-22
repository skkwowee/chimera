"""Monazite. Constrain forecasts by each potential shooter's gun.

Estimate when every live player's active gun can next fire. Downweight
early time bins by the proportion still accessible after that delay.
Use a floor of 5% because switching and tick uncertainty can break a
hard bound. Learn corrections by weapon, burst, accuracy, reload and
opposition for all four intervals. No future state is used.
The baseline is the archived Bastnasite integrated timing run.

Evaluate opposing gun killer and interval on the full development
sample. Current relative to -16 timers, shuffled ownership among
live teammates and no initial timing correction use the same clock
network, seed sequence and labels. Optional sound substitutions affect
only estimated anonymous channels. All features are spectator data.
"""

import numpy as np
from clinozoisitearm16 import FAMILY
from monaziteear16 import EDGES, OUT, STEPS, Clock, adjust, bearings, indices, inputs, run, torch, windows
from monazitekit16 import BANK

TEST = ("prior", "free", "stale", "peer", "quiet", "angle", "long")
D = 18


def path(s, k):
    return OUT / f"monazitenet-{s}-{k}-local.npz"


def read(t):
    with np.load(BANK) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        x = f["x"]
        gun = f["items"][f["code"]]
    return x, gun


def features(t, raw, name, age=0):
    j = 1 - age // 16
    now = raw[:, j]
    x = np.nan_to_num(now)
    family = np.stack([np.isin(name[:, j], g) for g in FAMILY], 2)
    ready = family.any(2) & (x[..., 8] > 0) & (x[..., 9] == 0)
    primary = now[..., 3] / 2 - now[..., 0] * 64
    switch = (now[..., 4] - now[..., 0]) * 64
    delay = (np.maximum(np.nan_to_num(primary), np.nan_to_num(switch)) - age).clip(0, 128)
    left = delay * ready
    span = np.diff(np.r_[0, EDGES])
    fraction = ((EDGES - left[..., None] + 1) / span).clip(0.05, 1)
    cost = np.log(fraction)
    fire = np.stack(
        [
            ready,
            x[..., 9] > 0,
            (x[..., 8] <= 3) & ready,
            left / 64,
            (left > 8),
            (left > 24),
            x[..., 1].clip(0, 12) / 12,
            x[..., 2].clip(0, 1),
            x[..., 5].clip(0, 12) / 12,
            (x[..., 1] > 0) & ready,
        ],
        -1,
    )
    terms = np.concatenate([family, fire, cost], 2).astype("f")
    assert terms.shape[-1] == D + 4 and np.isfinite(terms).all()
    return terms * t["live"][..., None], left


def setup(t):
    raw, name = read(t)
    a, _ = features(t, raw, name)
    b, _ = features(t, raw, name, 16)
    return a, b, bearings(t)


def design(t, u, state, k):
    current, older, angle = state
    extra = (older if k == "stale" else current).copy()
    if k == "peer":
        extra = extra[np.arange(len(extra))[:, None], indices(t["live"])]
    if k == "prior":
        extra[:, :, :D] = 0
    if k == "free":
        extra[:, :, D:] = 0
    flags = np.c_[windows(t, u, "learn"), extra.reshape(len(extra), -1)]
    data = adjust(t, angle, "bearing") if k == "angle" else t
    args = inputs(data, u, u["info"], "nosound" if k == "quiet" else "learn")
    return args, flags, STEPS * (2 if k == "long" else 1)


class Timer(Clock):
    def __init__(self, *args):
        super().__init__(*args)
        self.mechanics = torch.nn.Parameter(torch.zeros(args[0], D, 8, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset):
        width = 10 * (D + 4)
        n, m = live.shape[:2]
        features = offset[..., -width:].reshape(n, m * 10, D + 4)
        effect = (2 * (features[..., :D] @ self.mechanics)).reshape(n, m, 10, 8)
        shooter = effect[..., :4] + features[..., D:].reshape(n, m, 10, 4)
        shift = shooter.index_select(2, self.dk) + effect[..., 4:].index_select(2, self.dv)
        return super().forward(x, e, z, live, op, offset[..., :-width], shift)


if __name__ == "__main__":
    run(path, lambda s: ("timer",) + (TEST if s == "strict" else ()), setup, design, Timer)
