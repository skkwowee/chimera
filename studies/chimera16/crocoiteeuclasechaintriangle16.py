"""Learn the reply conditional on a specific first victim.
Training examples use the event victim, test examples use the held top candidate."""

import numpy as np
from crocoiteeuclasechainnet16 import FILE as NET
from crocoiteeuclasechainnet16 import GRID, ROOT, development, fit, g, sample, torch, transform
from crocoiteeuclaseexitgrid16 import PAIR, RAYS

FILE = ROOT / "crocoiteeuclasechaintriangle-local.npz"


def features(a, x, pos, ix, h, mode):
    actor = pos[a["t"][ix], a["u"][ix]]
    rival = pos[a["t"][ix, None], a["v"][ix]]
    k = np.arange(len(ix))
    victim = rival[k, h]
    diff = rival - victim[:, None]
    r = rival - actor[:, None]

    def length(v):
        return np.linalg.norm(v, axis=-1).clip(1)

    unit = r / length(r)[:, :, None]
    cos = (unit * unit[k, h, None]).sum(2).clip(-1, 1)
    angle = np.arccos(cos)
    delta = length(diff)
    extra = np.stack(
        [
            np.log1p(delta) - 6,
            np.exp(-delta / 300),
            np.exp(-delta / 900),
            diff[:, :, 2] / 150,
            angle,
            np.exp(-angle * 5),
            np.exp(-angle * 2),
            length(r) / 1800,
        ],
        2,
    )
    focus = np.broadcast_to(x[ix, h, None, 17:], (*extra.shape[:2], 69)).copy()
    if mode in ("plain", "pair"):
        extra *= 0
    if mode == "pair":
        focus *= 0
    return np.concatenate([x[ix], focus, extra], 2).astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as a, np.load(NET) as b, np.load(PAIR) as p, np.load(RAYS) as f:
        v = b["v"]
        train = np.flatnonzero(v.any(1))
        m = len(train)
        ix = np.r_[train, np.arange(len(v))]
        y = b["y"][ix]
        live = a["live"]
        i, h = np.where(live)
        np.testing.assert_array_equal(p["v"], a["v"][i, h])
        idx = a["s"][a["q"][ix]]
        pos = f["now"][:, :, :3]
        data = {key: a[key] for key in ("u", "t", "v")}
        xx = {mode: transform(a, mode) for mode in ("full", "freeze", "solo", "wrong", "mute", "stale")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        key = split + "_"
        with np.load(PAIR) as p:
            risk = np.zeros_like(live, dtype=float)
            risk[i, h] = p[key + "full"][:, 6]
        top = risk.argmax(1)
        out[key + "top"] = top
        chosen = np.r_[v[train].argmax(1), top]
        mask = live[ix] & (np.arange(5) != chosen[:, None])
        assert not y[:m][~mask[:m]].any()
        for mode, x in [*xx.items(), ("pair", xx["full"]), ("plain", xx["full"])]:
            inp = features(data, x, pos, ix, chosen, mode)
            pred = fit(inp, y, mask, tr[:, idx] & (np.arange(len(ix)) < m), te[:, idx], 882)
            out[key + mode] = pred[m:]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
