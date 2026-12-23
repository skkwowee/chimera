"""Train on realized first pairs inside training folds only. Evaluate
every feasible pair in held rounds, including pairs that never happen."""

import numpy as np
from crocoitetriobase16 import RETURN, K, R, V, inputs, labels
from crocoitetrionet16 import FILE as EDGE
from crocoitetrionet16 import ROOT, development, fit, g, read, sample, torch

FILE = ROOT / "crocoitetrioreply-return-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a = read()
    d = development()[0]
    b = labels(z, a)
    with np.load(EDGE) as f:
        for key, value in b.items():
            np.testing.assert_array_equal(f[key], value)
    s = b["s"]
    live = b["live"]
    r, j = np.where(live[:, K] & live[:, V] & live[:, R].any(2))
    allowed = live[r[:, None], R[j]]
    selected = b["pair"][r] == j
    assert (selected & b["trade"][r]).sum() == b["trade"].sum()
    x, design = inputs(z, a)
    victim = x[r, V[j], :3]
    killer = x[r, K[j], :3]
    ally = x[r[:, None], R[j], :3]
    gap = np.linalg.norm(ally - victim[:, None], axis=2)
    direct = ally - killer[:, None]
    delta = victim - killer
    cos = (direct * delta[:, None]).sum(2) / (
        np.linalg.norm(direct, axis=2) * np.linalg.norm(delta, axis=1)[:, None]
    ).clip(1)
    relative = np.stack([np.exp(-gap / 400), cos], axis=2).astype("f")

    def make(mode):
        features = design(mode)
        reply = features[r[:, None], RETURN[j]]
        context = features[r, j][:, None, [2, 4, 5, 6, 11, 12, 13, 18, 21, 23, 26]]
        return np.concatenate(
            [
                reply,
                np.broadcast_to(context, (len(r), 4, context.shape[2])) * (mode != "alone"),
                relative * (mode != "alone"),
            ],
            2,
        )

    save = dict(r=r, j=j)
    print(len(r), selected.sum(), allowed.sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        train = tr[:, s[r]] & selected
        test = te[:, s[r]]
        for mode in ("full", "basic", "still", "mute", "alone"):
            if split != "strict" and mode == "alone":
                continue
            p = fit(make(mode), allowed, b["slot"][r], train, test, 441, 180)
            assert not p[:, :4][~allowed].any()
            save[split + "_" + mode] = p[:, :4].copy()
            print(split, mode, p[selected, 4].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
