"""Hiddenite. Does nonfatal damage conditional on the exchange buy round value?

Preserve the Bayberry pricing table over 36 casualty states. In each
training fold, fit matched logistic round models with and without the
HP lost on surviving players over the next two seconds. Include both
sides' casualties in both models. Apply half the log odds change to
each held price, using expected loss conditional on who loses more
players, an approximation to conditioning on both counts. No held
forecast enters training. Marginalization and player rotation controls
hold both the price fits and count probabilities fixed. Plain uses the
unadjusted held count estimate. Oracle figures use actual later state
retrospectively and cannot be used at impact. Development only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from bastnasitevalue16 import prepare
from hiddenitescore16 import LAW, OUT, SPLIT, boot, data, joint, path, price, read, scopes
from scipy.special import expit, logit


def panel(z, s, ctx, grid, state):
    p = read(z, s, "linked", path)
    t = z["t"]
    i = np.arange(len(state))
    live = t["live"]
    counts = p["count"].astype(float)
    counts /= counts.sum(1, keepdims=True)
    table, _, direct = price(z, s)
    share = counts @ LAW
    orient = np.repeat([1.0, -1.0], 5)
    hp = z["hp"]
    attackers = t["roles"][:, :, :2].any(2)
    gear = t["pos"][:, :, 3, 7].clip(0, 7000) / 5000
    urgency = (z["count"].min(1) <= 2)[:, None]
    weight = np.stack([np.full_like(hp, 5), 3 * gear, 3 * attackers, 3 * (hp <= 0.5), 3 * urgency * live], 2)
    weight *= orient[:, None]
    observed = hp * (z["last"] > 0) - z["last"]
    known = grid[i, state]
    penalty = np.zeros_like(table)
    slopes = np.empty((len(i), weight.shape[-1]))
    full = np.zeros_like(table)
    for a, b in zip(*v.splits(z["d"], t, s), strict=True):
        x = v.intercept(v.design(ctx, a))
        train = np.c_[x[a], known[a]]

        def baseline(w, x=x, b=b):
            return (x[b] @ w[: x.shape[1]])[:, None] + grid[b] @ w[x.shape[1] :]

        beta = v.fit(train, z["y"][a], 300)
        extra = (observed[..., None] * weight).sum(1)
        k = extra.shape[1]
        other = v.fit(np.c_[train, extra[a]], z["y"][a], 300)
        full[b] = baseline(beta)
        penalty[b] = baseline(other[:-k]) - full[b]
        slopes[b] = other[-k:]
    d = (weight * slopes[:, None, :]).sum(2)
    log = logit(table.clip(1.0e-8, 1 - 1.0e-8))
    out = dict(plain=(counts * table).sum(1), objective=direct)
    truth = dict(count=expit(full[i, state]), wear=expit(full[i, state] + penalty[i, state] + (d * observed).sum(1)))
    alive, _, loss = joint(z, p)
    flat = joint(z, p, True)[2]
    # Permute conditional fractional loss only, preserving the probability
    # of surviving in each possible direction of the exchange.
    peer = alive * np.take_along_axis(loss / alive.clip(1.0e-20), z["peer"][:, None, :], 2)
    for name, prob in [("linked", loss), ("flat", flat), ("peer", peer)]:
        wear = (prob * hp[:, None, :]) / share[:, :, None].clip(1.0e-20)
        shift = penalty + (wear * d[:, None, :]).sum(2) @ LAW.T
        out[name] = (counts * expit(log + 0.5 * shift)).sum(1)
        if name == "linked":
            out["full"] = (counts * expit(log + shift)).sum(1)
            out["joint_model"] = (counts * expit(full + shift)).sum(1)
            out["count_model"] = (counts * expit(full)).sum(1)
    return out, truth


def main():
    z = data()
    _, _, ctx, state, grid, _ = prepare(z)
    masks = scopes(z)
    stats = {tag: boot(z, i) for tag, i in masks.items()}
    rows = []
    for s in SPLIT:
        out, obs = panel(z, s, ctx, grid, state)
        pairs = [("linked", k) for k in ("plain", "flat", "peer", "objective")]
        pairs.extend([("full", "plain"), ("joint_model", "count_model")])
        for src, panelname, pairlist in [(out, "forecast", pairs), (obs, "retrospective", [("wear", "count")])]:
            for name, ref in pairlist:
                for tag, i in masks.items():
                    u, w = src[name][i], src[ref][i]
                    a, b = (u - z["y"][i]) ** 2, (w - z["y"][i]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            task=panelname,
                            model=name,
                            ref=ref,
                            n=len(i),
                            score=a.mean(),
                            base=b.mean(),
                            shift=abs(w - u).mean(),
                            **stats[tag](b - a),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hiddeniteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='plain'").to_string(index=False))


if __name__ == "__main__":
    main()
