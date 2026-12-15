"""Train an equal-sized control for each cyclic assignment under fresh initialization."""

from functools import partial

import numpy as np
import torch
from difference15 import Difference
from normalize15 import prepare
from rate15 import SEEDS
from sequence15 import train
from slotinput15 import GROUPS, check, view
from swing15 import DEST, load_forecasts, partition, round_weights

FRESH = (7315, 7415, 7515, 7615, 7715, 7815)
KINDS = ("posture", "orientation", "combined", "motion")


def make(x, live, kind, k):
    if kind != "combined":
        return view(x, live, kind, k)
    out = view(x, live, "aligned", k)
    out[..., list(GROUPS["motion"])] = torch.where(live.all(1)[:, None, None, None], 0.0, x[..., 15:19])
    return out


def main():
    from coordinate14 import no_map
    from features14 import development
    from search14 import target

    assert set(SEEDS).isdisjoint(FRESH)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, _ = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    c, x, live = no_map(d, h, r, "cuda")
    truth = target(d, y, "direction")
    t = torch.tensor(truth, device="cuda", dtype=torch.float32)
    splits = []
    for fold in range(8):
        tr, te = partition(d, fold)
        tr = tr[truth[tr] >= 0]
        scaled = prepare((c, x, live), tr, "all")[0]
        wt = round_weights(d.iloc[tr])
        w = torch.zeros_like(t)
        w[torch.tensor(tr, device="cuda")] = torch.tensor(wt / wt.mean(), device="cuda", dtype=torch.float32)
        splits.append((tr, te, scaled, w))
    for kind in ("off", "state", *KINDS):
        for k in range(5 if kind in KINDS else 1):
            z = torch.cat([make(a, b, kind, k) for a, b in zip(x.split(512), live.split(512), strict=True)])
            assert torch.isfinite(z).all()
            pred = np.full((len(FRESH), len(dev)), np.nan)
            for tr, te, scaled, w in splits:
                for i, seed in enumerate(FRESH):
                    pred[i, te] = train(
                        (scaled, z, live),
                        t,
                        w,
                        tr,
                        te,
                        17,
                        True,
                        seed,
                        factory=partial(Difference, mode="teams"),
                        checkpoints=(8,),
                    )[0]
            assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
            np.save(DEST / f"rotation-{kind}-{k}.npy", pred)
            print(kind, k, flush=True)
            del z


if __name__ == "__main__":
    check()
    main()
