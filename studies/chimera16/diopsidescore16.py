"""Diopside. Are the helper, timing and survival predictable?

Sum squared errors over ten slots per pause. Exposure and clock
gap use Aegirine's current sight, readiness and flash definition.
Mask other players before scoring. Compare Relay with a product
of two older predictions. Use gun death as proxy for any death,
timing of first damage as proxy for time of death, and the
threat's first damage source as proxy for first other ally.
Raw discards self hits. Renorm removes self and redistributes
the mass across remaining sources and no hit. Neither proxy can
identify a later helper if the player struck first. For Within,
preserve Relay death and helper marginals but make them independent,
keeping the same predicted early versus late split. Development only.
"""

import numpy as np
import pandas as pd
from aegirinegain16 import LONG
from aegirinehelp16 import OUT, assess_one, bank, development, exposure, loadkit, local, models, read
from augitereply16 import FILE as OLD
from diopsiderelay16 import FILE, MAIN, SELF, TEST, choose, events


def problem(z, m):
    b = bank(z)
    kit = loadkit(z)
    j, match = choose(z, b, kit)
    y, _, time, death, h, kill = events(z, j, match)
    risk, gap, backup = exposure(z, b, kit)
    j = j[m]
    row = np.arange(len(j))[:, None]

    def picked(x):
        return x[m][row, np.arange(10), j % 5]

    live = match[m].sum(2) > 0
    edge = picked(risk)
    assert (edge == risk[m].any(2)).all()
    masks = dict(
        all=live, edge=edge, gap=picked(gap), killer=local(z)[m] == z["killer"][m, None], backup=picked(backup)
    )
    return j, y[m], time[m], death[m], h[m], kill[m], masks


def stats(q):
    p = q[:, :, :15].reshape(-1, 10, 5, 3)
    a = p.sum(2)
    return dict(
        full=q,
        assist=p.sum(3),
        help=a.sum(2),
        alive=a[..., 0],
        early=a[..., 1],
        late=a[..., 2],
        death=q[:, :, 15] + a[..., 1:].sum(2),
        named=p[:, :, :, 0],
        order=np.concatenate([a, q[:, :, 15:]], 2),
    )


def merge(helper, death, before, ok):
    both = helper * death[..., None]
    a = np.stack([helper - both, both * before, both * (1 - before)], 3)
    none = 1 - helper.sum(2, keepdims=True)
    other = none * np.stack([death, 1 - death], 2)
    q = np.concatenate([a.reshape(len(ok), 10, 15), other], 2) * ok[..., None]
    np.testing.assert_allclose(q.sum(2), ok, atol=2e-6)
    assert q.min() > -1e-6
    return q


def separate(q, ok):
    p = q[:, :, :15].reshape(-1, 10, 5, 3)
    ratio = p[..., 1] / p[..., 1:].sum(3).clip(1e-14)
    a = stats(q)
    return merge(a["assist"], a["death"], ratio, ok)


def old(z, m, s, j, ok):
    d = models(OLD, z, m, s)["split"][:, :, 10:20].sum(2, dtype=float)
    t = models(LONG, z, m, s)["time_race"].astype(float)
    order = np.triu(np.ones((5, 5)), 1) + np.diag([0.375, 0.375, 0.4375, 0.46875, 0.4875])
    aim = t[np.arange(len(t))[:, None], j]
    time = t.sum(2)
    weights = time / time.sum(2, keepdims=True).clip(1e-14)
    contact = aim.sum(3)
    before = ((aim @ order) * weights[:, :, None]).sum(3) / contact.clip(1e-14)
    helper = contact * (1 - SELF)
    rest = 1 - (SELF * contact).sum(2, keepdims=True)
    return dict(raw=merge(helper, d, before, ok), renorm=merge(helper / rest.clip(1e-14), d, before, ok))


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    j, y, time, death, _, _, masks = problem(z, m)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["threat"], j)
    actual = stats(y.astype(float))
    rows = []
    for tag, h in masks.items():
        print(
            tag,
            h.sum(),
            {k: int(((v > 0) & h).sum()) for k, v in actual.items() if v.ndim == 2},
            "ties",
            ((time == death) & (death < 999) & h).sum(),
            flush=True,
        )
    for s in ("strict", "teams", "maps"):
        raw = {k: v.astype(float) for k, v in models(FILE, z, m, s).items()}
        assert set(raw) == set(MAIN + (TEST if s == "strict" else ()))
        raw["within"] = separate(raw["clock"], masks["all"])
        raw.update(old(z, m, s, j, masks["all"]))
        pred = {k: stats(q) for k, q in raw.items()}
        for tag, h in masks.items():
            if s != "strict" and tag not in ("all", "edge"):
                continue
            for k, a in actual.items():
                if tag != "all" and k not in ("full", "help", "alive", "early", "late", "death"):
                    continue
                mask = h[..., None] if a.ndim == 3 else h
                assess_one(
                    rows,
                    here,
                    fr,
                    s,
                    np.ones(len(j), bool),
                    tag,
                    k,
                    a * mask,
                    {name: v[k] * mask for name, v in pred.items()},
                    "clock",
                )
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "diopsidescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
