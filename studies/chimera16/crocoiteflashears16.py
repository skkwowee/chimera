"""Separate the player's own recent firing from other actors' emissions.
Reuse the same folds, seeds, feature positions and training budget."""

import numpy as np
from crocoiteflashten16 import ROOT, development, fit, g, prepare, sample, torch

FILE = ROOT / "crocoiteflashears-remote-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    a, arm = prepare(z)
    q, u = a["q"], a["u"]
    s = a["s"][q]
    full = arm("full")
    # Last three blocks contain shot, step and damage. Each has two
    # self counts then teammate energy and four opponent summaries.
    np.testing.assert_array_equal(full[:, :-21], arm("mute")[:, :-21])
    assert not arm("mute")[:, -21:-7].any()
    out = dict(q=q, u=u, quiet=full[:, -21:-19].sum(1) == 0, external=full[:, -18] > 0)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("self", "other", "opponent", "team", "nosteps", "swap"):
            if split != "strict" and mode not in ("self", "other", "opponent"):
                continue
            x = full.copy()
            for start in (-21, -14):
                if mode == "self":
                    x[:, start + 2 : start + 7] = 0
                if mode == "other":
                    x[:, start : start + 2] = 0
                if mode == "opponent":
                    x[:, start + 3 : start + 7] = 0
                if mode == "team":
                    x[:, start + 2] = 0
                if mode == "nosteps" and start == -14:
                    x[:, start + 2 : start + 7] = 0
                if mode == "swap":
                    x[:, start + 2 : start + 7] = arm("wrong")[:, start + 2 : start + 7]
            p = np.mean([fit(x, a["y"], tr[:, s], te[:, s], seed).sum(0) for seed in (551, 552)], 0)
            out[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
