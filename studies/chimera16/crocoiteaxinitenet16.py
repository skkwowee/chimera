"""Forecast displacement in the player's last motion frame. A 26th
outcome represents death or round end. Training uses every live slot."""

import numpy as np
from crocoiteaxinitegrid16 import FILE as GRID
from crocoiteaxinitegrid16 import ROOT, development, rotate, sample
from crocoitelapisrace16 import F, g, tensor, torch

FILE = ROOT / "crocoiteaxinitenet-local.npz"


def inputs(a, mode):
    now = a["now"]
    prev = a["prev"]
    old = a["old"]
    yaw = a["yaw"]
    speed = a["speed"]
    velocity = rotate(speed, -yaw)
    before = rotate((prev[:, :2] - old[:, :2]) * 8, -yaw)
    facing = np.deg2rad(now[:, 3]) - yaw
    state = np.c_[now[:, 4:8], now[:, 8].clip(0, 30), now[:, 9:12], now[:, 14] > 0, a["u"] < 5]
    extras = np.c_[before, np.sin(facing), np.cos(facing), state]
    geometry = a["reach"]
    if mode == "mirror":
        geometry = np.roll(geometry, 8, axis=2)
    if mode in ("motion", "bare"):
        geometry *= 0
    if mode in ("local", "bare", "mirror"):
        extras *= 0
    return np.c_[velocity, geometry.reshape(len(now), -1), extras].astype("f")


def fit(x, y, tr, te, seed, use_prior):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 32), layer(32, y.shape[1]), layer(d, y.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (320, 256)) for h in tr]))
    w = tr.astype("f")
    w /= w.sum(1, keepdims=True)
    mean = w @ x
    mu = tensor(mean[:, None])
    sd = tensor(np.sqrt((w @ (x * x) - mean**2).clip(0.0001))[:, None])
    bias = tensor((w @ y)[:, None]).clamp_min(0.0001).log() * float(use_prior)
    x = tensor(x)
    y = tensor(y)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c + bias

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = -(run(ix, params, True).log_softmax(2) * y[ix]).sum()
        (loss / 256).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 160)
    with torch.no_grad():
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te]))
        pred = torch.cat([run(group, avg, False).softmax(2) for group in ids.split(256, 1)], 1).cpu().numpy()
        assert (te.sum(0) == 1).all()
        out = np.zeros(tuple(y.shape), "f")
        for h, a in zip(te, pred, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a:
        s = a["s"][a["q"]]
        idx = a["index"]
        out = dict(index=idx)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("local", "bare", "motion", "full", "mirror"):
                x = inputs(a, mode)
                assert np.isfinite(x).all()
                for t in (32, 64):
                    y = np.eye(26, dtype="f")[a["label" + str(t)]]
                    p = fit(x, y, tr[:, s], te[:, s], 797, True)
                    key = split + "_" + mode + str(t)
                    out[key] = p[idx]
                    if mode in ("local", "full") and t == 64:
                        out[key + "_all"] = p
                    print(key, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
