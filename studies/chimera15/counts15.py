"""Recover three change outcomes from ten player inactivity probabilities."""

import numpy as np
import pandas as pd
import torch
from compare15 import data
from integrate15 import offset
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def outcomes(p):
    """Independent player outcomes conditional on a scene. Last dimension is player."""
    q = p.reshape(*p.shape[:-1], 2, 5)
    mass = torch.ones_like(q[..., :1])
    for x in q.split(1, dim=-1):
        z = torch.zeros_like(x)
        mass = torch.cat((mass * (1 - x), z), -1) + torch.cat((z, mass * x), -1)
    joint = mass[..., 0, :, None] * mass[..., 1, None, :]
    return torch.stack(
        (joint.tril(-1).sum((-1, -2)), joint.diagonal(dim1=-2, dim2=-1).sum(-1), joint.triu(1).sum((-1, -2))), -1
    )


def check():
    from features14 import development

    d, h, r, y = development()
    labels, idx = targets(d, h, r)
    linked = idx >= 0
    loss = torch.tensor(labels[linked, :, 1] == 0, dtype=torch.float32)
    torch.testing.assert_close(outcomes(loss), torch.nn.functional.one_hot(torch.tensor(y[linked]).long(), 3).float())
    torch.manual_seed(15)
    p = torch.rand(7, 4, 10, requires_grad=True)
    q = outcomes(p)
    torch.testing.assert_close(q.sum(-1), torch.ones_like(q[..., 0]))
    torch.testing.assert_close(outcomes(p.roll(5, -1)), q.flip(-1))
    torch.testing.assert_close(outcomes(p[..., [1, 3, 0, 4, 2, 9, 5, 6, 8, 7]]), q)
    q[..., 2].sum().backward()
    assert torch.isfinite(p.grad).all()
    print("Verified", linked.sum(), "linked labels and count distribution invariants")
    return h[:, -1, :, 5] > 0, linked


def main():
    live, linked = check()
    frame, y, base, valid = data()
    d, labels, m = load_forecasts()
    selected = np.load(DEST / "refit.npz")
    change = offset((base + selected["change"].mean(0)[valid]) / 2, 0.1)
    direction = offset(
        0.75 * m["candidate"]["direction"][valid, 1].astype(float) + 0.25 * selected["side"].mean(0)[valid], 0.15
    )
    control = np.stack([change * (1 - direction), 1 - change, change * direction], axis=1)
    forecasts = {"selected": control}
    for name in ("shuffle", "status", "transition", "feedback"):
        with np.load(DEST / f"transitions-{name}.npz") as a:
            inactive = a["players"][valid, :, 1, 0] * live[frame.index]
        q = outcomes(torch.tensor(inactive, dtype=torch.float64)).numpy()
        forecasts[name] = q
        forecasts[name + "_quarter"] = 0.75 * control + 0.25 * q
    rows = []
    for name, q in forecasts.items():
        np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
        assert (q >= 0).all()
        prob = q[:, 0] + q[:, 2]
        side = q[:, 2] / prob.clip(min=1e-12)
        for subset, use in [
            ("all", np.ones(len(y), bool)),
            ("linked", linked[frame.index]),
            ("unlinked", ~linked[frame.index]),
            ("outside_nuke", frame["map"].ne("nuke").to_numpy()),
        ]:
            w = weights(frame)[use]
            w /= w.sum()
            changed = use & (y == 1)
            u = weights(frame[y == 1])[use[y == 1]]
            u /= u.sum()
            rows.append(
                dict(
                    recipe=name,
                    subset=subset,
                    windows=use.sum(),
                    change=w @ (prob[use] - y[use]) ** 2,
                    mean=w @ prob[use],
                    observed=w @ y[use],
                    direction=u @ (side[changed] - (labels[valid][changed] == 2)) ** 2,
                    three=w @ ((q[use] - np.eye(3)[labels[valid][use]]) ** 2).sum(1),
                )
            )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(
        table.iloc[0][["change", "direction"]].to_numpy(float), [0.13238428381699055, 0.20696409763131687]
    )
    table.to_csv(DEST / "counts.csv", index=False)
    print(table.query("subset=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
