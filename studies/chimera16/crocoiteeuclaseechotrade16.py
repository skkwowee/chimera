"""Conditional joint forecasts. Post-kill sight, timing and replies are labels only."""

import numpy as np
from crocoiteeuclaseduelistnet16 import ROOT, SEEDS, data, development, g, objective, sample, torch, train
from crocoiteeuclaseexitgrid16 import FILE as GRID
from crocoiteeuclaseexitgrid16 import OUT, RAW, RAY
from scipy.special import logit, softmax

FILE = ROOT / "crocoiteeuclaseechotrade-local.npz"
MODES = ("clock", "lag", "view", "joint", "aux", "plain", "wide")


def events(z, b, y):
    with np.load(OUT / "popfire-local.npz") as e, np.load(RAW) as a, np.load(RAY) as r:
        q, j, u = b["q"], b["j"], b["u"]

        i = b["s"][q]
        clock = (100 * z["r"][i].astype(np.int64) + u) * 10**7 + z["t"][i] + 32 * (1 + j)
        rnd, t, src, dst, gun, kind, _ = e["events"].T
        k = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 1) & (gun == 1)
        stream = np.sort((100 * rnd[k].astype(np.int64) + dst[k]) * 10**7 + t[k])
        kill = b["kill"]
        after = clock + kill.clip(max=64)
        lag = np.r_[stream, 10**18][np.searchsorted(stream, after, "right")] - after

        np.testing.assert_array_equal((kill <= 64) & (lag <= 128), y[:, 6] > 0)

        for f in (a, r):
            np.testing.assert_array_equal(f["s"], b["s"])
            np.testing.assert_array_equal(f["off"], np.arange(32, 161, 8))
        grid = 4 * j + (kill.clip(max=64) + 7) // 8
        alive = a["x"][q, grid, u, 5] > 0
        seen = r["seen"][q, grid, :, u]
        sight = seen.any(1)
        assert not np.any(sight & ~alive)
        trade = y[:, 6] > 0
        return dict(
            clock=trade.astype(int) + (trade & (kill.clip(max=64) + lag > 64)),
            lag=trade.astype(int) + (trade & (lag > 32)),
            alive=alive,
            sight=sight,
            reply=lag.clip(max=129),
            seen=seen,
        )


def conditional(lab, base, n, mode):
    labels = torch.as_tensor(lab, device="cuda")

    def loss(ix, hazard, logits):
        y = labels[ix]

        def ce(i, j):
            return -(y[..., i:j] * logits[..., i:j].log_softmax(-1)).sum() / 180

        loss = ce(5, 5 + n)
        if mode == "aux":
            loss = loss + ce(8, 10)
        if mode == "wide":
            loss = (
                loss
                + torch.nn.functional.binary_cross_entropy_with_logits(logits[..., 8:], y[..., 8:], reduction="sum")
                / 180
            )
        return loss + base(ix, hazard, logits)

    return loss


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    with np.load(GRID) as b:
        np.testing.assert_array_equal(t, b["t"])
        np.testing.assert_array_equal(u, b["u"])
        out = events(z, b, y[t, u])
    out["y"] = y[t, u, :7]
    kill = y[t, u, 2, None]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            group = out["lag" if mode == "lag" else "clock"].copy()
            if mode == "view":
                group = (group > 0).astype(int)
            n = 2 if mode == "view" else 3
            if mode in ("view", "joint"):
                group += n * out["sight"]
                n *= 2
            target = np.eye(n, dtype="f")[group] * kill
            if mode == "aux":
                target = np.c_[target, np.eye(2, dtype="f")[out["sight"].astype(int)] * kill]
            lab = y.copy()
            lab[:, :, 5 : 5 + target.shape[1]] = 0
            lab[t, u, 5 : 5 + target.shape[1]] = target
            base = objective(hp, truth, "one")
            fn = conditional(lab, base, n, mode) if mode != "plain" else base
            forecasts = []
            for seed in SEEDS:
                v = train(
                    x,
                    lab,
                    mask,
                    hp,
                    tr[:, i],
                    te[:, i],
                    (0.25, 0, 0),
                    seed,
                    heads=8 if mode == "plain" else 5,
                    edge_loss=fn,
                    outputs=5 + target.shape[1],
                )[t, u]
                logits = logit(v[:, 5:].clip(1e-15, 1 - 1e-7))
                pred = softmax(logits[:, :n], axis=1) * v[:, 2, None] if mode != "plain" else v[:, 5:8]
                if mode == "aux":
                    pred = np.c_[pred, softmax(logits[:, n:], axis=1)[:, 1] * v[:, 2]]
                forecasts.append(np.c_[v[:, :3], pred])
            out[split + "_" + mode] = np.mean(forecasts, axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
