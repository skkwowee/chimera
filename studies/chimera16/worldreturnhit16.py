"""Factor a return kill into damage on the reply shooter and conversion. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, development
from worldpoolthird16 import main as run


def incoming(t, delta, row, p, q, alive, second, actual):
    d = development()[0]
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    hit = np.zeros(len(row), bool)
    prior = np.zeros_like(hit)
    lead = np.zeros(len(row))
    for j in np.flatnonzero(second):
        k = row[j]
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - t["tick"][k] - delta[k]
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1) & (dt > 0)
        reply = dt[legal & (kind == 1)].min()
        valid = legal & (dt > reply) & (dt <= reply + 128)
        hurt = valid & (kind == 0) & (hp > 0) & (b == p[j]) & (a != q[j]) & alive[k, a.clip(0, 9)]
        hit[j] = hurt.any()
        if hit[j]:
            lead[j] = dt[hurt].min() / 64
            prior[j] = dt[hurt].min() < dt[valid & (kind == 1)].min(initial=9999)
    assert not (actual & ~hit).any()
    return hit, prior, lead


def main():
    rows = []
    alerts = []

    def extension(
        split,
        meta,
        g,
        eligible,
        t,
        delta,
        row,
        p,
        q,
        alive,
        second,
        late,
        possible,
        actual,
        quick,
        slow,
        base,
        detail,
        swap,
        predict,
        assess,
        total,
    ):
        hit, prior, lead = incoming(t, delta, row, p, q, alive, second, actual)
        assert not hit[~possible].any()
        x = np.c_[base, detail]
        conditional = np.flatnonzero(hit)
        m = eligible[row] & second
        print(
            split, "hit, prior, prior converted", hit[m].sum(), prior[m].sum(), (prior & actual & m).sum(), flush=True
        )
        harms = {}
        conversions = {}
        for name, feat in [
            ("detail", x),
            ("basic", base),
            ("health", np.c_[base, detail[:, 0]]),
            ("peer", np.c_[base, detail[swap]]),
        ]:
            harms[name] = np.stack(predict(feat, label=hit))
            conversions[name] = np.stack(predict(feat, train=conditional))
        harms["swap"] = harms["detail"][:, swap]
        conversions["swap"] = conversions["detail"][:, swap]
        for name, bank, label, mask in [
            ("incoming", harms, hit, second & possible),
            ("conversion", conversions, actual, hit),
        ]:
            scores = {}
            for key, (a, b) in bank.items():
                prob = total(np.where(late, b, a) * second)
                scores[key] = ((prob - total(label)) ** 2)[:, None]
            compare(
                rows,
                meta,
                g,
                eligible & (total(mask) > 0),
                16,
                name,
                split,
                scores,
                [("detail", k) for k in bank if k != "detail"],
                ["conditional"],
            )
        risks = {}
        seq = np.flatnonzero(eligible)
        seq = seq[np.argsort((t["tick"] + delta)[seq], kind="stable")]
        for key, (a, b) in harms.items():
            risk = total(quick * a + slow * b)
            risks[key] = ((risk - total(hit)) ** 2)[:, None]
            peak = pd.Series(risk[seq]).groupby(g[seq]).max().sort_values(ascending=False).to_numpy()
            budget = round(len(peak) * 0.1)
            sel = seq[risk[seq] >= peak[budget - 1]]
            _, take = np.unique(g[sel], return_index=True)
            use = sel[take]
            assert len(use) == budget
            ok = use[total(hit)[use] > 0]
            alerts.append(
                dict(
                    split=split,
                    model=key,
                    events=hit[m].sum(),
                    prior=prior[m].sum(),
                    converted_prior=(prior & actual & m).sum(),
                    lethal=actual[m].sum(),
                    rounds=len(peak),
                    calls=budget,
                    hits=len(ok),
                    errors=budget - len(ok),
                    expected=risk[use].sum(),
                    median_s=np.median(total(lead)[ok]) if len(ok) else np.nan,
                )
            )
        compare(
            rows,
            meta,
            g,
            eligible,
            16,
            "incoming",
            split,
            risks,
            [("detail", k) for k in harms if k != "detail"],
            ["joint"],
        )
        for name, h, c in [
            ("factor", "detail", "detail"),
            ("simple", "basic", "basic"),
            ("hp", "detail", "health"),
            ("exposure", "detail", "basic"),
            ("finish", "basic", "detail"),
            ("rotate", "swap", "swap"),
        ]:
            prob = harms[h] * conversions[c]
            assert (prob <= harms[h]).all()
            assess(name, *prob)
        return [("factor", k) for k in ["full", "base", "simple", "hp", "exposure", "finish", "rotate"]] + [
            ("hp", "full"),
            ("exposure", "full"),
        ]

    run(extension, "worldreturnhit16")
    for data, key in [(rows, "damage"), (alerts, "alerts")]:
        pd.DataFrame(data).to_csv(OUT / f"worldreturnhit16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
