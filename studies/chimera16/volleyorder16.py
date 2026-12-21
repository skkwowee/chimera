"""Forecast the second directed elimination given each possible first one.

A first gun death removes ten links. The 40 remaining links can share
a shooter, punish that shooter or belong to four different players.
Use a conditional logit with a common second-link score plus role and
cross-pair terms. Rotate the *first* participants within the living
team for the cross-pair term only. Keep the legal mask, roles and
second-link score fixed as design inputs, refitting all coefficients.

Save held linear predictors, sufficient to recover any of the 2,000
orders without storing dense probabilities. Exclude unresolved ties
from conditional rank training and diagnostic scoring.
"""

import numpy as np
import pandas as pd
from cascadepath16 import score
from commitjoint16 import data
from commitstrict16 import compare
from edgepick16 import fit
from edgepick16 import read as board
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import softmax
from volleyfirst16 import folds
from volleygrid16 import RUN, SAME, SECOND, TRADE, read

ROLE = 2 * np.stack([SAME, TRADE, RUN], axis=2).astype("f")
# Align each follow-up link so a is on the first killer's side.
A = np.where(RUN, I[SECOND], J[SECOND])
B = np.where(RUN, J[SECOND], I[SECOND])
assert (J[:, None] != B).all()


def context(h, z, g):
    x = h[g["r"], -1, :, :3]
    distance = np.linalg.norm(x[:, :, None] - x[:, None], axis=3)
    return dict(
        valid=z["valid"], near=np.exp(-distance / 650).astype("f"), risk=score(z, True), peer=g["peer"].astype(int)
    )


def unary(z):
    return np.concatenate([z["state"], z["cue"], z["forward"][:, :, :5], z["side"][:, :, :5]], axis=2)


def links(c, i, k, wrong):
    # Cross-pair features depend on the first death candidate only.
    # Keep the actual role flags even under the wrong assignment.
    u, v = I[k], J[k]
    if wrong:
        u, v = c["peer"][i, u], c["peer"][i, v]
    a, b = A[k], B[k]
    u, v = u[..., None], v[..., None]
    ix = i[..., None]
    near = c["near"]
    danger = c["risk"]
    s = near[ix, v, b]
    partner = near[ix, u, a] * ~(SAME[k] | TRADE[k])
    support = danger[ix, 5 * b + u % 5]
    repeat = danger[ix, 5 * u + b % 5]
    alt = danger[ix, 5 * a + v % 5]
    return np.stack([s, s * SAME[k], s * TRADE[k], partner, support, repeat, alt, alt * RUN[k]], axis=-1).astype("f")


def train(t, z, c, d, n, split):
    r = t["r"]
    x = unary(z)
    use, groups = folds(d, r, n, split)
    obs = np.flatnonzero((t["l"] >= 0) & ~t["alt"] & ~t["last"])
    k = t["k"][obs]
    slots = SECOND[k]
    y = slots == t["l"][obs, None]
    valid = c["valid"][obs[:, None], slots]
    assert not (y & ~valid).any()
    local = x[obs[:, None], slots]
    base = np.concatenate([local, ROLE[k]], axis=2)
    features = dict(full=np.concatenate([base, links(c, obs, k, False)], axis=2))
    if split == "strict":
        features.update(role=base, wrong=np.concatenate([base, links(c, obs, k, True)], axis=2), plain=local)
    params = {name: np.zeros((len(r), mat.shape[2] - x.shape[2] + 50), "f") for name, mat in features.items()}
    for step, (a, b) in enumerate(groups):
        tr = a[obs]
        width = x.shape[2]
        for key, mat in features.items():
            beta = fit(mat[tr], valid[tr], y[tr])
            params[key][b, :50] = x[b] @ beta[:width]
            params[key][b, 50:] = beta[width:]
        if step % 25 == 0:
            print(split, step, flush=True)
    np.savez(OUT / f"volleyorder-{split}-local.npz", r=r[use], **{k: v[use] for k, v in params.items()})
    if split != "strict":
        return []
    pred = {key: project(c, par, obs, k, key == "wrong") for key, par in params.items()}
    with np.load(OUT / "volleyfirst-strict-local.npz") as f:
        p = f["full"][obs[:, None], slots]
        pred["reuse"] = p / p.sum(1, keepdims=True)
    out = []
    for group, mask in dict(
        all=obs >= 0, core=r[obs] < n, extra=r[obs] >= n, late=t["time"][obs] >= 192, early=t["lead"][obs] <= 64
    ).items():
        frame = d.iloc[r[obs[mask]]]
        w = np.ones(len(frame)) / len(frame)
        for task in ("link", "run", "trade", "repeat"):
            if task != "link" and group != "all":
                continue
            target = dict(run=RUN, trade=TRADE, repeat=SAME).get(task)

            def loss(p, target=target, mask=mask):
                err = p - y
                v = (err**2).sum(1) if target is None else (err * target[k]).sum(1) ** 2
                return v[mask]

            for key, ref in [
                ("full", "role"),
                ("full", "wrong"),
                ("full", "plain"),
                ("full", "reuse"),
                ("role", "plain"),
            ]:
                old, new = loss(pred[ref]), loss(pred[key])
                pick = pred[key].argmax(1)
                out.append(
                    dict(
                        scope=group,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(frame),
                        top=(pick[mask] == y[mask].argmax(1)).sum(),
                        base=w @ old,
                        brier=w @ new,
                        gain=w @ (old - new),
                        **compare(frame, old - new, w),
                    )
                )
    return out


def project(c, par, i, k, wrong=False):
    # Both one sampled link per row and all fifty candidates supported.
    slots = SECOND[k]
    scores = par[i[..., None], slots]
    if par.shape[1] >= 53:
        scores += np.sum(ROLE[k] * par[i, None, 50:53], axis=-1)
    if par.shape[1] > 53:
        scores += np.sum(links(c, i, k, wrong) * par[i, None, 53:], axis=-1)
    valid = c["valid"][i[..., None], slots]
    raw = np.where(valid, scores, -np.inf)
    raw[~valid.any(-1)] = 0
    return softmax(raw, axis=-1) * valid


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = read()
    g, _ = data()
    z, _ = board()
    for table in (z, g):
        np.testing.assert_array_equal(table["r"], t["r"])
    c = context(h, z, g)
    np.savez(OUT / "volleyorder-context-local.npz", r=t["r"], **c)
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        rows += train(t, z, c, d, n, split)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "volleyorder.csv", index=False)
    print(df.head(10).iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
