"""What drives site access value? Preserve inventory and player motion
while ablating block-specific information from both sites."""

import numpy as np
from crocoitejasperfocus16 import PRIOR, ROOT, ROUTE, development, fields, g, inputs, run, sample, torch

FILE = ROOT / "crocoitejasperlane-drive-local.npz"


def isolate(z, f, mode):
    # Block indices follow inputs() in jasperrace. Hold speed at zero.
    x = inputs(z, f, "still").copy()
    lane = x[:, :28].reshape(-1, 2, 14)
    groups = dict(
        time=[0, 1, 2, 3, 4, 13],
        defense=[3, 4, 6, 8, 9],
        attack=[5, 7, 9],
        force=[5, 6, 7, 8, 9],
        race=[3, 4],
        power=[9],
    )
    if mode in groups:
        lane[:, :, groups[mode]] = 0
    if mode == "release":
        x[:, 28:31] = 0
    if mode == "clock":
        lane[:, :, [2, 13]] = 0
        x[:, -1] = 0
    if mode == "near":
        lane[:, 1] = 0
    if mode == "far":
        lane[:, 0] = 0
    if mode == "swap":
        # Reverse on a reproducible half of boards. A global reversal would
        # merely permute linear coefficients, leaving predictions unchanged.
        swap = np.random.default_rng(274).random(len(f["s"])) < 0.5
        rev = lane[:, ::-1].copy()
        for k in (3, 4, 6, 8, 9):
            lane[swap, :, k] = rev[swap, :, k]
    if mode == "nosort":
        # Remove site order completely by retaining sums and absolute gaps.
        a, b = lane[:, 0].copy(), lane[:, 1].copy()
        lane[:, 0] = a + b
        lane[:, 1] = abs(a - b)
    return x


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(PRIOR) as bank:
        s = f["s"]
        np.testing.assert_array_equal(s, bank["s"])
        delta, terminal = fields(f)
        out = dict(s=s)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in (
                "full",
                "time",
                "defense",
                "attack",
                "force",
                "race",
                "power",
                "release",
                "clock",
                "near",
                "far",
                "swap",
                "nosort",
            ):
                if split != "strict" and mode in ("power", "clock", "attack", "nosort"):
                    continue
                state = np.c_[f["state"], isolate(z, f, mode)]
                result = run(state, delta, f["y"][:, 3:], f["path"], tr[:, s], te[:, s], bank[split], terminal)
                out[split + "_" + mode] = result[:, 0]
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
