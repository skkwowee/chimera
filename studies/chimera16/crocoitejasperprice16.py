"""Price fixed predicted combat paths conditional on access and time.
Joint model resolves plant versus no plant and the winner in each case.
No held-out path or plant label is supplied to the forecasting functions."""

import numpy as np
from crocoitejasperprior16 import FILE as PRIOR
from crocoitejasperrace16 import ROOT, ROUTE, development, g, inputs, sample, torch

FILE = ROOT / "crocoitejasperprice-model-local.npz"


def units(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def solve(x, y, w, penalty):
    # Fold-parallel penalized Newton updates. Intercept is unpenalized.
    d = x.shape[2]
    reg = torch.eye(d, device="cuda") * penalty
    reg[0, 0] = 0
    beta = torch.zeros(len(x), d, 1, device="cuda")
    for _ in range(14):
        p = (x @ beta).sigmoid()
        grad = x.transpose(1, 2) @ ((p - y) * w) + reg @ beta
        if grad.abs().max().item() < 0.005:
            break
        h = x.transpose(1, 2) @ (x * (w * p * (1 - p))) + reg
        step = torch.linalg.solve(h, grad)
        scale = (x @ step).abs().amax(1, keepdim=True).clamp_min(3) / 3
        beta -= step / scale
    assert grad.abs().max().item() < 0.03
    return beta


def run(state, delta, y, obs, tr, te, mass, terminal, joint=False, penalty=120):
    params = np.zeros((len(y), 4))
    x = units(state)
    target = units(y)[None]
    observed = units(delta[np.arange(len(y)), obs])
    for lo in range(0, len(tr), 12):
        sub = tr[lo : lo + 12]
        idx, j = np.where(te[lo : lo + 12])
        if not len(j):
            continue
        w = units(sub)[:, :, None]
        mu = (w.transpose(1, 2) @ x) / w.sum(1, keepdim=True)
        sd = (((x - mu) ** 2 * w).sum(1, keepdim=True) / w.sum(1, keepdim=True)).sqrt().clamp_min(0.025)
        z = torch.cat([torch.ones_like(w), ((x - mu) / sd).clamp(-5, 5)], 2)
        a = torch.cat([z, observed.expand(len(sub), -1, -1)], 2)
        xt = z[idx, j]
        extra = units(delta[j])

        def predict(weights, xt=xt, extra=extra, idx=idx):
            k = xt.shape[1]
            b = weights[idx]
            return ((xt[:, None] @ b[:, :k]) + (extra @ b[:, k:])).sigmoid().squeeze(2).cpu().numpy()

        def expected(p, j=j):
            return (np.where(terminal[j] >= 0, terminal[j], p) * mass[j]).sum(1)

        plant = target[:, :, :1]
        win = target[:, :, 1:]
        params[j, 0] = expected(predict(solve(a, win, w, penalty)))
        if joint:
            p = predict(solve(a, plant, w, penalty))
            pre = predict(solve(a, win, w * (1 - plant), penalty))
            post = predict(solve(a, win, w * plant, penalty))
            params[j, 1] = expected((1 - p) * pre + p * post)
            params[j, 2] = (p * (terminal[j] < 0) * mass[j]).sum(1)
            direct = solve(z, win, w, penalty)
            params[j, 3] = (xt[:, None] @ direct[idx]).sigmoid().cpu().numpy().ravel()
    return params


def fields(f):
    t, c = f["t"], f["c"]
    gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
    margin = f["margin"]
    delta = np.stack(
        [4 * margin, 4 * (gap - gap[:, :1]), (margin == 0) * 2.0, np.broadcast_to([0, 0, 0, 2, 2, 2, 2, 0], t.shape)], 2
    )
    terminal = np.where((t > 0) & (c > 0), -1, (c == 0).astype(int))
    return delta, terminal


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(PRIOR) as bank:
        s = f["s"]
        np.testing.assert_array_equal(s, bank["s"])
        y = f["y"][:, 3:]
        obs = f["path"]
        delta, terminal = fields(f)
        out = dict(s=s)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("base", "still", "race", "wrong", "clock", "reverse"):
                if split != "strict" and mode in ("reverse", "clock"):
                    continue
                state = np.c_[f["state"], inputs(z, f, mode)]
                joint = mode in ("base", "still", "race")
                result = run(state, delta, y, obs, tr[:, s], te[:, s], bank[split], terminal, joint)
                out[split + "_" + mode] = result[:, 0]
                if joint:
                    for j, name in enumerate(("joint", "plant", "direct"), 1):
                        out[split + "_" + mode + name] = result[:, j]
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
