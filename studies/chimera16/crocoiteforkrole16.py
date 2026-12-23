"""Decompose player information beyond the fixed Bond board summary.
Slot branches select people by roles observable at the current kill.
Keep the same encoder and training objective across each ablation."""

import numpy as np
from crocoiteforkset16 import ROOT, development, features, fit, g, labels, matrices, sample, torch

FILE = ROOT / "crocoiteforkrole-groups-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    make = features(z, s)
    mask, aux, design = matrices(z, a)
    x = make("full").astype("f")
    player = design("full")
    killer = np.arange(10) == z["p"][s, None]
    open_ = z["view"][s, 3].any(2)
    live = mask.any(2)
    flags = dict(
        full=live, killer=killer, others=~killer, rivals=mask[:, :, 1], team=mask[:, :, 0], screened=~open_, open=open_
    )
    # Preserve every slot for normalization, removing inputs on selected
    # rows would still leave a side-count signal. The board already has counts.
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, use in flags.items():
            if split != "strict" and mode in ("rivals", "team"):
                continue
            v = player * use[:, :, None]
            a[split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], 853, "solo", mask, v, aux)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
