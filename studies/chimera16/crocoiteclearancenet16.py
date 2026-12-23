"""Refit matched clearance variants. Check that base model predictions
are identical to the original Trio models before interpreting effects."""

import numpy as np
from crocoiteclearanceinputs16 import features
from crocoiteclearanceray16 import FILE as HULL
from crocoiteclearanceray16 import LINES
from crocoitetriofirst16 import FILE as OPEN
from crocoitetrionet16 import ROOT, development, fit, g, read, sample, torch
from crocoitetriopeek16 import FILE as RESPONSE

FILE = ROOT / "crocoiteclearancenet-hull-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a = read()
    d = development()[0]
    with np.load(LINES) as f:
        line = f["out"]
    with np.load(HULL) as f:
        body, ground = f["body"], f["ground"]
    (s, r, j, pair, slot, legal, allowed, selected), one, two = features(z, a, line)
    save = dict(s=s, r=r, j=j)
    for stage, design in enumerate((one, two)):
        base = design(line)
        delta = design(ground)
        width = 12 if stage == 0 else 8
        ext = delta[:, :, -width:]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("original", "body", "ground", "wide", "plus"):
                if split != "strict" and mode in ("original", "body"):
                    continue
                if mode == "original":
                    x = base
                elif mode == "body":
                    x = design(body)
                elif mode == "ground":
                    x = delta
                else:
                    x = np.concatenate([base, ext * (mode == "plus")], axis=2)
                if stage == 0:
                    p = fit(x, legal, pair, tr[:, s], te[:, s], 812)
                else:
                    p = fit(x, allowed, slot[r], tr[:, s[r]] & selected, te[:, s[r]], 441, 220)[:, :4].copy()
                if mode == "original":
                    with np.load(OPEN if stage == 0 else RESPONSE) as f:
                        np.testing.assert_array_equal(p, f[split + "_peek"])
                else:
                    save[split + "_" + mode + str(stage)] = p
                print(stage, split, mode, p.mean(), flush=True)
                del x
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
