"""Danburite. How much does the identity of the next victim matter?

Fit Pressure as in Iolite. Extend its logit with the actual first gun
victim class and reply during training, then average over 24 possible
held paths using the Fight model. Evaluate how much a fallen player's
health, inventory, carrier status, and access relative to surviving
teammates add. Compare replacing the name by a living peer, averaging
uniformly, and dropping the role interactions. A fractional tie enters
the training design as a mean. No state price is trained on held scores.
Hindsight uses future events for diagnosis only. Keep Pressure unchanged
for planted clocks. Primary strict development first Role vs Pressure.
"""

import numpy as np
import pandas as pd
from danburitefight16 import path, target
from danburitescore16 import FILE, read
from gapfresh16 import rotate
from iolitenet16 import data
from iolitevalue16 import development, expit, fit, intercept, prepare, stats
from sugilitenet16 import OUT, SPLIT, add


def paths(z, pre, bank):
    pos = z["pos"][pre, 2]
    live = bank["live"]
    row = np.arange(len(pos))[:, None]
    x = pos[row, z["order"][pre]]
    hp = x[..., 5] / 100
    gear = x[..., 7] / 5000
    armed = (x[..., 8] > 0) & (x[..., 9] == 0)
    near = np.exp(-z["main"][pre, :, 3][row, z["order"][pre]] / 700)
    status = bank["items"][..., 0] + 0.5 * bank["items"][..., 3]
    side = live.reshape(-1, 2, 5)
    count = side.sum(2).repeat(5, axis=1).clip(1)

    def center(a):
        same = (a * live).reshape(-1, 2, 5).sum(2).repeat(5, axis=1)
        return (a - same / count) * live

    attrs = np.stack([center(a) for a in (hp, gear, armed, near, status, gear * hp)], -1)
    attrs = attrs * np.where(np.arange(10) < 5, -1.0, 1.0)[None, :, None]
    # T untraded, T traded, CT untraded, CT traded, four other outcomes.
    category = np.r_[np.tile([0, 1], 5), np.tile([2, 3], 5), 4, 5, 6, 7]
    shared = np.broadcast_to(np.eye(8)[category], (len(x), 24, 8))
    detail = np.pad(attrs.repeat(2, axis=1), ((0, 0), (0, 4), (0, 0)))
    return np.concatenate([shared, detail], 2), rotate(live), side


def setup():
    z = add(data())
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    reg, here, _, _, p, post = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    assert len(u) == 9020 and p["first"].sum() == 1808
    b = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], p["aim"][:, :7], p["aim"][:, :7] * p["first"][:, None]]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    full_y = d.win.to_numpy(float)
    row = demo[z["r"][u]]
    groups = dict(first=p["first"], all=np.ones(len(u), bool), pre=~post, early=p["first"] & ~post)
    with np.load(FILE) as f:
        bank = dict(f)
    pre = bank["u"]
    np.testing.assert_array_equal(pre, u[~post])
    np.testing.assert_array_equal(y[~post], bank["win_t"])
    scenarios, peer, live = paths(z, pre, bank)
    truth = target(bank)[:, 50:74]
    features = np.zeros((len(u), scenarios.shape[2]))
    features[~post] = np.einsum("ij,ijk->ik", truth, scenarios)

    def panel(s):
        q = read(pre, s, "reply", path)

        def shuffle(src):
            named = src[:, :20].reshape(-1, 10, 2)
            shifted = named[np.arange(len(pre))[:, None], peer] * bank["live"][..., None]
            total = named.reshape(-1, 2, 5, 2).sum(2)
            even = total[:, :, None] * live[..., None] / live.sum(2)[:, :, None, None].clip(1)
            return [np.c_[v.reshape(len(v), 20), src[:, 20:24]] for v in (shifted, even)]

        swapped, even = shuffle(q)
        changed, blind = shuffle(truth)
        versions = dict(
            role=q[:, :24],
            head=q[:, 24:48],
            cycle=swapped,
            random=even,
            seen=truth,
            seen_cycle=changed,
            seen_random=blind,
        )
        for dist in versions.values():
            np.testing.assert_allclose(dist.sum(1), 1.0, atol=2e-6)
        out = {}
        for train, test in zip(*z[s], strict=True):
            t, v = train[u], test[u]
            legal = np.isin(demo, np.unique(row[t]))
            assert not legal[z["r"][u[v]]].any()
            mu = reg[legal].mean(0)
            sd = reg[legal].std(0).clip(0.05)
            coef = fit(intercept(((reg[legal] - mu) / sd).clip(-5, 5)), full_y[legal], 100)
            prior = intercept(((here - mu) / sd).clip(-5, 5)) @ coef
            a = intercept(((b - b[t].mean(0)) / b[t].std(0).clip(0.05)).clip(-5, 5))
            base = fit(a[t], y[t], 300, prior[t])
            pressure = expit(prior[v] + a[v] @ base)
            out.setdefault("pressure", np.zeros(len(u)))[v] = pressure
            w = v & ~post
            held = v[~post]
            for width in (8, 14):
                block = features[:, :width] * 3
                coef = fit(np.c_[a[t], block[t]], y[t], 300, prior[t])
                base = prior[w] + a[w] @ coef[:-width]
                effect = scenarios[held, :, :width] @ (3 * coef[-width:])
                price = expit(base[:, None] + effect)
                for k, dist in versions.items():
                    if width == 8 and k not in ("role", "seen"):
                        continue
                    name = k if width == 14 else "side_" + k
                    result = out.setdefault(name, np.zeros(len(u)))
                    result[v] = pressure
                    result[w] = (price * dist[held]).sum(1)
        out["mix"] = (out["role"] + out["pressure"]) / 2
        out["name"] = np.clip(out["pressure"] + out["role"] - out["random"], 0, 1)
        if s == "strict":
            ix = groups["first"]
            np.testing.assert_allclose(((out["pressure"][ix] - y[ix]) ** 2).mean(), 0.181876930, atol=1e-8)
        return out

    return fr, y, groups, panel


def main():
    fr, y, groups, panel = setup()
    rows = []
    for s in SPLIT:
        out = panel(s)
        for label, ix in groups.items():
            for k, v in out.items():
                if k == "pressure":
                    continue
                for ref in ("pressure",) if k == "role" else ("pressure", "role"):
                    score = (v[ix] - y[ix]) ** 2
                    base = (out[ref][ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=label,
                            model=k,
                            ref=ref,
                            n=ix.sum(),
                            score=score.mean(),
                            base=base.mean(),
                            gain=(base - score).mean(),
                            forecast=v[ix].mean(),
                            observed=y[ix].mean(),
                            **stats(fr[ix], base - score),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "danburiteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and model=='role'").to_string(index=False))


if __name__ == "__main__":
    main()
