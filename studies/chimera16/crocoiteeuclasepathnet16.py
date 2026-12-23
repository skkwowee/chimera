"""Forecast contact with projected exposure under opposing movement controls."""

import numpy as np
from crocoiteeuclaseray16 import FILE as RAYS
from crocoiteeuclaseray16 import ROOT, development, sample
from crocoitephenakiteroll16 import rotate
from crocoitespodumenelead16 import FILE as LEAD
from crocoitespodumenelead16 import build, fit, g, spatial, torch

FILE = ROOT / "crocoiteeuclasepathnet-local.npz"


def paths(a, file=RAYS):
    with np.load(file) as f:
        np.testing.assert_array_equal(a["s"], f["s"])
        keys = f["q"] * 4 + f["j"]
        k = np.searchsorted(keys, a["q"] * 4 + a["j"])
        np.testing.assert_array_equal(keys[k], a["q"] * 4 + a["j"])
        now = f["now"]
        ray = f["line"]
        gaze = f["gaze"]
        enemy = f["pair"]
    u = a["u"]
    live = now[:, :, 5] > 0
    perm = rotate(live)
    clear = now[:, :, 14] <= 0

    def feature(mode):
        cols = []
        use = {
            "freeze": [0] * 3,
            "back": [6] * 3,
            "old": [7] * 3,
            "self": [4] * 3,
            "rival": [5] * 3,
            "half": [2] * 3,
        }.get(mode, [1, 2, 3])
        actor = perm[k, u] if mode == "wrong" else u
        for h in use:
            line = ray[:, h] & enemy
            sight = line & (gaze <= 45) & clear[:, :, None]
            aim = line * np.exp(-gaze / 15) * clear[:, :, None]
            for v in (line, sight, aim):
                cols.extend([v[k, actor].max(1), v[k, :, actor].max(1)])
            cols.extend(
                [sight[k, actor].sum(1), sight[k, :, actor].sum(1), (sight[k, actor] & sight[k, :, actor]).sum(1)]
            )
            help_count = sight.sum(1)[k] - sight[k, actor]
            cols.extend([(help_count * sight[k, actor]).sum(1), (help_count * sight[k, :, actor]).sum(1)])
        z = np.column_stack(cols).astype("f")
        if mode == "none":
            z *= 0
        if mode == "solo":
            z.reshape(-1, 3, 11)[:, :, 9:] = 0
        return z

    return feature


def build_inputs(z):
    a, make = build(z)
    with np.load(LEAD) as f:
        out = {k: f[k] for k in ("q", "j", "u", "s", "y", "blind", "lag", "step", "gun")}
    j = a["j"]
    keep = (j < 3) & a["ok"][a["q"], np.minimum(j + 1, 3)]
    for k in ("q", "j", "u"):
        np.testing.assert_array_equal(a[k][keep], out[k])
    _, _, extra = spatial(z, a)
    base = np.c_[make("outside")[keep], extra("context")[keep]]
    path = paths(out)

    def design(mode):
        return np.c_[base, path(mode)]

    return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build_inputs(z)
    i = a["s"][a["q"]]
    inputs = {k: make(k) for k in ("full", "none", "freeze", "back", "old", "self", "rival", "half", "wrong", "solo")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*inputs.items(), ("direct", inputs["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 2:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 953, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
