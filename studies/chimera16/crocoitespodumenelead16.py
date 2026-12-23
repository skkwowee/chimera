"""Predict first event timing directly and with auxiliary tasks.
All players alive now remain in the risk set even if they die early."""

import numpy as np
from crocoitephenakiteroll16 import RAY
from crocoitespodumenebearing16 import ROOT, build, development, fit, g, sample, spatial, torch
from crocoitespodumenereview16 import timing

FILE = ROOT / "crocoitespodumenelead-local.npz"
NAMES = ["delayed", "within", "middle", "immediate", "late", "untouched", "turn", "new", "death", "outgoing", "trade"]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    q, j, u, s = a["q"], a["j"], a["u"], a["s"]
    i = s[q]
    keep = (j < 3) & a["ok"][q, np.minimum(j + 1, 3)]
    lag = timing(z, a)
    y = a["y"]
    labels = np.c_[
        (lag > 32) & (lag <= 64),
        lag <= 64,
        (lag > 16) & (lag <= 32),
        lag <= 16,
        (lag > 48) & (lag <= 64),
        lag > 64,
        y[:, [9, 10, 5, 8, 1]],
    ].astype("f")
    np.testing.assert_array_equal(labels[:, 0] + labels[:, 2] + labels[:, 3], labels[:, 1])
    _, flags, extra = spatial(z, a)
    with np.load(RAY) as b:
        unseen = ~b["seen"][q, 4 * j, u].any(1)
        safe = ~b["seen"][q, 4 * j, :, u].any(1)
    out = {k: v[keep] for k, v in dict(q=q, j=j, u=u, y=labels, lag=lag, blind=unseen & safe, **flags).items()}
    out["s"] = s
    inputs = {}
    external = np.any(make("full") != make("outside"), axis=0)
    assert external.sum() == 8
    for mode in ("full", "static", "context", "wrong", "earlier", "solo", "mute"):
        x = make(mode if mode in ("static", "solo", "mute") else "outside")
        if mode in ("static", "solo"):
            x[:, external] = 0
        scene = extra(mode if mode in ("wrong", "earlier", "context") else "context" if mode == "mute" else "full")
        inputs[mode] = np.c_[x[keep], scene[keep]]
    print(out["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*inputs.items(), ("direct", inputs["full"])]:
            target = out["y"].copy()
            if mode == "direct":
                target[:, 2:] = 0
            out[split + "_" + mode] = fit(x, target, tr[:, i[keep]], te[:, i[keep]], 937, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
