"""Refresh the individual player encoder on still-live four-second paths.
A shared model sees the decision age, with a frozen-input refit control."""

import numpy as np
from crocoiteforkrefresh16 import boards, landmark
from crocoiteforkset16 import ROOT, development, fit, g, matrices, sample, torch

FILE = ROOT / "crocoiteforklive-refresh-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = boards(z)
    s = a["s"]
    h = a["h"]
    masks = []
    people = []
    targets = []
    for delay in (0, 16, 32):
        current = landmark(z, delay)
        if delay:
            current["remaining"] = z["remaining"] - delay
            current["x"][:, 2] = z["x"][:, np.searchsorted(z["off"], delay - 8)]
        x = current["x"][:, 4]
        live = x[:, :, 5] > 0
        rr = np.arange(len(live))
        # FeedTen builds all currently active boards. Keep only the subset
        # that has not yet had an intervening opposing gun death or plant.
        ok = (current["remaining"] > 0) & live[rr, z["p"]] & live[:, :5].any(1) & live[:, 5:].any(1)
        u = np.flatnonzero(ok)
        ix = np.searchsorted(u, s[h == delay])
        np.testing.assert_array_equal(u[ix], s[h == delay])
        mask, aux, design = matrices(current, dict(s=u))
        masks.append(mask[ix])
        people.append(design("full")[ix])
        targets.append(aux[ix])
    mask = np.concatenate(masks)
    player = np.concatenate(people)
    aux = np.concatenate(targets)
    print(len(s), mask.shape, player.shape, flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "board", "old", "oldslot", "oldboard"):
            if split != "strict" and mode == "oldboard":
                continue
            x = np.c_[a["x_old" if mode in ("old", "oldboard") else "x_full"], h].astype("f")
            j = a["idx"] if mode in ("old", "oldslot") else np.arange(len(s))
            a[split + "_" + mode] = fit(
                x, a, tr[:, s], te[:, s], 874, "board" if mode == "board" else "solo", mask[j], player[j], aux[j]
            )
            print(split, mode, flush=True)
    np.savez(FILE, **{k: v for k, v in a.items() if not k.startswith("x_")})


if __name__ == "__main__":
    main()
