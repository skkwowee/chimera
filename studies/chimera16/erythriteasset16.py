"""Erythrite. Does it matter who is lost and how much damage remains?

For each count outcome replace resource changes by conditional means,
a plug-in approximation on the logit scale. Controls assume casualties
are uniformly sampled within each side or damage is averaged over count
outcomes. Use held predictions exclusively. Development only.
"""

import numpy as np
import pandas as pd
from erythritehealth16 import FILE, resources, targets
from erythriteprice16 import development, g, groups, law, m, read, roster


def design(z, v, stock, damage, us, them):
    dead = targets(z)[-1]
    sign = np.where(np.arange(10) // 5 == z["u"][:, None] // 5, 1, -1)
    start = (stock * sign[..., None]).sum(1)
    table = [law(q, z) for q in np.split(v, 4, axis=1)]
    mass = table[0]
    change = np.stack(table[1:], 2) * np.where(z["u"] < 5, 1, -1)[:, None, None]
    change /= mass[:, :, None].clip(min=1e-10)
    change[:, :, :2] -= start[:, None, :]
    # Ignore equipment pickups. Subtract damage only
    # on the surviving roster. Elimination removes all its resources.
    delta = -(dead * sign).sum(1)
    lost = -(stock * (dead * sign)[..., None]).sum(1)
    wound = (stock[:, :, 0] * damage * ~dead * sign).sum(1)
    actual = np.c_[delta, lost, wound]
    a, b = np.indices((6, 6)).reshape(2, -1)
    us_mean = (stock * (sign > 0)[..., None]).sum(1) / us[:, None]
    them_mean = (stock * (sign < 0)[..., None]).sum(1) / them[:, None]
    uniform = b[None, :, None] * them_mean[:, None, :] - a[None, :, None] * us_mean[:, None, :]
    net = np.broadcast_to(b - a, mass.shape)
    # Only differences in the 36 conditional expectations are used.
    possible = np.concatenate([net[..., None], change], -1)
    np.testing.assert_allclose(mass.sum(1), 1, atol=2e-6)
    return actual, possible, mass, uniform


def predict(z, core, cv, actual, possible, mass, uniform):
    out = {k: np.zeros(len(mass)) for k in ("net", "health", "gear", "assets", "uniform", "damage", "flat")}
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        test = st(core[te])
        for name, cols in [
            ("net", [0]),
            ("health", [0, 1]),
            ("gear", [0, 2]),
            ("assets", [0, 1, 2]),
            ("damage", [0, 1, 2, 3]),
        ]:
            b = m.logistic(np.c_[x, 4 * actual[tr][:, cols]], z["win"][tr].astype(float), penalty=120)
            n = x.shape[1]
            h = (test @ b[:n])[:, None]
            p = possible[te][:, :, cols]
            out[name][te] = (mass[te] * m.expit(h + 4 * (p @ b[n:]))).sum(1)
            if name == "assets":
                p[:, :, 1:] = uniform[te]
                out["uniform"][te] = (mass[te] * m.expit(h + 4 * (p @ b[n:]))).sum(1)
            if name == "damage":
                p[:, :, 3] = (p[:, :, 3] * mass[te]).sum(1)[:, None]
                out["flat"][te] = (mass[te] * m.expit(h + 4 * (p @ b[n:]))).sum(1)
    return out


def main():
    z, _, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, _, _ = roster(z)
    stock, damage = resources(z)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        args = design(z, arms[split + "_split"], stock, damage, us, them)
        pred = predict(z, core, cv, *args)
        scores = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        for scope, i in groups(z, us, them).items():
            for a, b in [
                ("net", "health"),
                ("net", "gear"),
                ("net", "assets"),
                ("uniform", "assets"),
                ("net", "damage"),
                ("assets", "damage"),
                ("flat", "damage"),
            ]:
                g.summarize(
                    rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, ["win"], scores[a][i], scores[b][i]
                )
        print(split, {k: v.mean().round(7) for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "erythriteasset.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
