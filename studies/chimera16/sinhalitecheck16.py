"""Sinhalite. Is pickup forecasting learning beyond proximity?

Conditional logit over the live T options vs no pickup within five
seconds. Compare joint and standalone learning to distance and velocity
and to a refit with the closest opponent for each T. First eligible
unresolved drop per round and all such clocks. No conditioning on
future survival or round length. Development, held predictions only.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sinhalitepick16 import OUT, TEST, path, target
from sinhalitescore16 import SPLIT, read, record, setup


def basic(z, b, u, ix):
    live = b["live"][ix]
    r = u[ix]
    row = np.arange(len(r))[:, None]
    pos = z["pos"][r, 2][row, z["order"][r]]
    old = z["pos"][r, 1][row, z["order"][r]]
    d = b["initial"][ix, :5]
    dist = np.linalg.norm(pos[:, :5, None, :3] - pos[:, None, 5:, :3], axis=-1)
    opponent = np.where(live[:, None, 5:], dist, 1e4).min(2)
    last = np.linalg.norm(old[:, :5, :3] - b["marker"][ix, None], axis=2)
    gain = (last - d).clip(-80, 80) / 60
    near = np.exp(-d / 350)
    ct = np.exp(-opponent / 500)
    hp = pos[:, :5, 5] / 100
    clock = z["time"][r, None] / 100

    def cols(*args):
        return np.stack(np.broadcast_arrays(*args), -1).astype(float)

    simple = cols(near, d.clip(max=2200) / 1100, np.exp(-d / 120), d < 160, d < 400, d < 800, d < 1200)
    movement = cols(
        near, gain, gain * near, hp, clock, live[:, 5:].sum(1)[:, None] / 5, live[:, :5].sum(1)[:, None] / 5
    )
    running = np.concatenate([simple, movement[..., 1:]], 2)
    pressure = cols(ct, ct * near, ct * hp, ct * gain, opponent < 300)
    return dict(distance=simple, movement=running, pressure=np.concatenate([running, pressure], 2))


def fit(x, live, truth, t, v):
    observed = x[t][live[t]]
    a = ((x - observed.mean(0)) / observed.std(0).clip(0.1)).clip(-4, 4)
    a = np.concatenate([np.ones_like(a[..., :1]), a], -1)
    train = a[t]
    eligible = live[t]
    y = truth[t]

    def logits(x, allowed, beta):
        return np.pad(np.where(allowed, x @ beta, -1e4), ((0, 0), (0, 1)))

    def objective(beta):
        logs = log_softmax(logits(train, eligible, beta), axis=1)
        penalty = 4 * beta
        penalty[0] = 0
        grad = np.einsum("ijk,ij->k", train, (np.exp(logs) - y)[:, :5])
        return -(logs * y).sum() + 0.5 * beta @ penalty, grad + penalty

    opt = minimize(objective, np.zeros(a.shape[2]), jac=True, method="L-BFGS-B")
    assert opt.success
    return softmax(logits(a[v], live[v], opt.x), axis=1)


def short(p):
    return np.c_[p[:, :5], p[:, 5:11].sum(1)]


def main():
    z, b, u, fr, _ = setup()
    ix = b["opened"]
    r = u[ix]
    frame = fr[ix]
    y = target(b)[ix]
    reach = short(y)
    live = b["live"][ix, :5]
    panel = basic(z, b, u, ix)
    early = np.zeros(len(y), bool)
    early[first(z["r"][r], z["tick"][r], -np.arange(len(y)))] = True
    use = dict(
        all=np.ones(len(y), bool),
        first=early,
        multiple=live.sum(1) >= 2,
        far=np.where(live, b["initial"][ix, :5], 1e5).min(1) > 250,
    )

    def errors(v):
        return dict(named=((v - reach) ** 2).sum(1), pickup=(v[:, 5] - reach[:, 5]) ** 2)

    def score(p):
        return errors(short(p)) | dict(
            timed=((p[:, :11] - y[:, :11]) ** 2).sum(1),
            win=(p[:, 17] - y[:, 11]) ** 2,
            plant=(p[:, 18] - y[:, 12]) ** 2,
        )

    rows = []
    for s in SPLIT:
        q = read(u, s, "joint", path)[ix]
        tests = dict(head=errors(q[:, 11:17]) | dict(win=(q[:, 19] - y[:, 11]) ** 2, plant=(q[:, 20] - y[:, 12]) ** 2))
        for k in ("single", "copy") + (TEST if s == "strict" else ()):
            a = read(u, s, k, path)[ix]
            tests[k] = errors(a[:, 11:17]) if k == "direct" else score(a)
        for name, x in panel.items():
            estimate = np.zeros_like(reach)
            for t, v in zip(*z[s][..., r], strict=True):
                if v.any():
                    estimate[v] = fit(x, live, reach, t, v)
            np.testing.assert_allclose(estimate.sum(1), 1)
            tests[name] = errors(estimate)
        record(rows, s, frame, use, score(q), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sinhalitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='named' and ref=='single'").to_string(index=False))


if __name__ == "__main__":
    main()
