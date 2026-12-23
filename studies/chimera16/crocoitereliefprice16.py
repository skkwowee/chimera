"""Price changes in two-second survival from the same gunfire onset.
First observed shot per five-second bin while ten alive. Evaluate
after 32 ticks only if round still preplant and both sides alive."""

import numpy as np
import pandas as pd
from crocoiteflashvalue16 import predict, score, units
from crocoiteonairprice16 import design
from crocoiteonairten16 import FILE, NAMES, board, development, g, m, sample
from crocoitereliefnet16 import FILE as NEW
from crocoitereliefprior16 import FILE as PRIOR


def main():
    d = development()[0]
    z = sample()
    s, h, a, live, rays = board(z)
    x = design(d, z, s, h, a, live, rays)
    rr, r = np.unique(z["r"][s], return_inverse=True)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    start = np.searchsorted(s, s)
    assert (h[start] == 0).all()
    idx = np.flatnonzero(h == 32)
    first = np.zeros(len(s), bool)
    first[idx[np.unique(r[idx], return_index=True)[1]]] = True
    later = h == 32
    plan = units(dict(r=rr), r, dict(all=later, first=first, intact=later & live.all(1), loss=later & ~live.all(1)))
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as b, np.load(NEW) as original:
        np.testing.assert_array_equal(b["s"], s[idx])
        iq, iu = idx[b["q"]], b["u"]
        np.testing.assert_array_equal(np.where(live & later[:, None]), (iq, iu))
        act = units(dict(r=rr), r[iq], dict(all=iu >= 0, other=iu != z["i"][s[iq]], exposed=rays[iq, iu, :, 0].any(1)))
        target = b["y"]
        for key in ("s", "q", "u", "y"):
            np.testing.assert_array_equal(b[key], original[key])
        for key, v in dict(s=s, h=h).items():
            np.testing.assert_array_equal(f[key], v)
        q, u = f["q"], f["u"]
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def fill(v):
            p = np.ones_like(live, dtype=float)
            p[q, u] = v
            return p

        truth = fill(f["y"][:, 0])
        np.testing.assert_array_equal(truth, truth[start])
        actual = truth @ sign
        shooter = np.arange(10) == z["i"][s, None]
        same = np.arange(10) // 5 == z["i"][s, None] // 5
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            current = predict(x, y, cv)
            base = current[start]
            slope = np.zeros(len(s))
            for train, test in zip(*cv, strict=True):
                mat, _ = m.transform(x, train)
                remain = (truth * live) @ sign
                slope[test] = 4 * m.logistic(np.c_[mat, 4 * remain[train]], y[train], penalty=120)[-1]
            pred = dict(direct=current, frozen=base, half=(current + base) / 2)
            bank = {k.removeprefix(split + "_"): fill(f[k][:, 0]) for k in f.files if k.startswith(split + "_")}
            full = bank["full"]
            losses = {
                "short": (original[split + "_full"] - target) ** 2,
                "legacy": (f[split + "_full"][later[q]] - target) ** 2,
            }
            np.testing.assert_array_equal(f["y"][later[q]], target)
            for key in b.files:
                if not key.startswith(split + "_"):
                    continue
                mode = key.removeprefix(split + "_")
                raw = b[key].astype(float)
                v = full.copy()
                v[iq, iu] = raw[:, 0]
                bank["graph" + mode] = v
                if mode != "direct":
                    losses[mode] = (raw - target) ** 2
            score(rows, d, act, split, "actor", losses, NAMES, "full")
            score(
                rows,
                d,
                act,
                split,
                "death",
                dict(full=losses["full"][:, :1], direct=(b["strict_direct"] - target[:, :1]) ** 2),
                ["dead"],
                "full",
            ) if split == "strict" else None
            known = np.where(live, full[start], 1.0)
            risk = {name: (v, v[start]) for name, v in bank.items()}
            risk.update(
                known=(known, full[start]),
                source=(np.where(shooter, full, known), full[start]),
                friends=(np.where(same, full, known), full[start]),
                opponents=(np.where(~same, full, known), full[start]),
            )
            errors = {}
            for name, (v, old) in risk.items():
                diff = (v - old) @ sign
                odds = np.exp(slope * diff)
                p = base * odds / (1 - base + base * odds)
                pred["only_" + name] = p
                pred["blend_" + name] = (p + current) / 2
                err = (v - truth) ** 2
                errors[name] = np.c_[err.mean(1), (v @ sign - actual) ** 2, ((err * ~shooter).sum(1) / 9)]
            score(rows, d, plan, split, "future", errors, ["player", "margin", "others"], "full")
            for p in pred.values():
                np.testing.assert_allclose(p[start], base[start], atol=1e-8)
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for ref in ("blend_graphfull", "blend_graphcopy"):
                score(rows, d, plan, split, ref, loss, ["win"], ref)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitereliefprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
