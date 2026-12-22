"""Topaz. At the tie, compare an old branch to a fresh read.

After observing a named equalizer within five seconds, retrieve the
corresponding precomputed branch from the previous one-player lead.
Condition only on the first pair, marginalizing over its timing. No
price update uses the true second event. Compare fresh two-second
forecasts at the same tie using Ruby and the same held rounds. Use
the last available precursor per tie and require both clocks eligible.
Timed reweights types with the observed first timing given the first pair.
Use pooled seed probabilities to approximate the type-specific allocations.
Guard omits tracks with implausible or missing current or previous poses.
The tie must be current and the round active at that read. Every
subsequent outcome counts including no response. Development only.
"""

import numpy as np
import pandas as pd
from rubymove16 import path as lanes
from rubyscore16 import first, unpack
from rubyscore16 import read as update
from rubyscore16 import targets as fresh
from topazscore16 import OUT, SPLITS, bootstrap, development, load, read, relation, targets


def main():
    z, _ = load()
    t = targets(z)
    u = fresh(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        i, q, _, pairs = read(z, s, "link")
        lookup = {tuple(k): b for b, k in enumerate(z["kills"][i])}
        chosen = {}
        for b, j in enumerate(i):
            if not (t["ahead"][j] and t["source"][j] < 10 and t["victim"][j] // 5 == z["i"][j] // 5):
                continue
            k = (z["r"][j], z["tick"][j] + t["lag"][j], t["source"][j], t["victim"][j])
            if k in lookup:
                at = lookup[k]
                if u["even"][i[at]]:
                    chosen[at] = b
        new = np.array(sorted(chosen))
        old = np.array([chosen[k] for k in new])
        prev = i[old]
        current = i[new]
        index = t["one"][prev]
        p0 = unpack(q[old])[:, :, :, :5].sum((1, 4)).reshape(-1, 50)
        amount = p0[np.arange(len(old)), index]
        assert (amount > 0).all()
        expected = pairs[old, index] / amount[:, None]
        assert expected.sum(1).max() <= 1.00001
        raw = np.where(u["source"][current] < 10, 5 * u["victim"][current] + u["source"][current] % 5, 50)
        np.testing.assert_array_equal(t["two"][prev], raw)
        named = raw < 50
        side = z["i"][current] // 5
        rate = side[:, None] == np.arange(50) // 25
        table = dict(old=expected)
        r = np.arange(len(prev))
        full = unpack(q[old])[:, :, :, :5].reshape(len(prev), 3, 50, 4)[r, :, index]
        timed = full[r, t["phase"][prev]]
        factor = timed / timed.sum(1, keepdims=True).clip(1.0e-12)
        ratio = expected * amount[:, None] / full.sum(1)[r[:, None], relation()[index]].clip(1.0e-12)
        table["timed"] = ratio * factor[r[:, None], relation()[index]]
        assert table["timed"].sum(1).max() <= 1.00001

        def valid(k, state=z):
            x = state["past"][k]
            jump = np.linalg.norm(np.diff(x[:, :, :, :3], axis=1), axis=-1)
            bad = (jump > np.array([200, 100, 100])[None, :, None]).any(1) | (x[..., 5] <= 0).any(1)
            return ~(bad & state["live"][k]).any(1)

        guard = valid(current) & valid(prev)
        for key in ("race", "joint", "direct", "motion", "static"):
            j, l, _ = update(z, s, key, lanes) if key in ("motion", "static") else update(z, s, key)
            np.testing.assert_array_equal(i, j)
            table[key] = unpack(l[new])[:, :, :, :5].sum((1, 4)).reshape(-1, 50)
        table["mix"] = 0.5 * (table["motion"] + expected)
        table["mean"] = np.mean([table[k] for k in ("motion", "race", "direct", "joint")], 0)
        for name, group in (("count", 1), ("sides", 2), ("victims", 10)):
            a = table["timed"].reshape(len(old), group, -1)
            b = table["motion"].reshape(len(old), group, -1)
            x = b.sum(2, keepdims=True)
            y = a.sum(2, keepdims=True)
            table[name] = np.where(y > 1.0e-12, a * x / y.clip(1.0e-12), b).reshape(len(old), 50)
        hit = raw[:, None] == np.arange(50)
        peak = table["motion"].max(1)
        calls = np.flatnonzero(peak >= 0.3)
        ids = calls[first(z["r"][current[calls]], z["tick"][current[calls]], peak[calls])]
        top = table["motion"].argmax(1)
        good = ids[raw[ids] == top[ids]]
        stat = bootstrap(d, z["r"][current[ids]])
        rows.append(
            dict(
                split=s,
                scope="calls",
                task="both",
                ref="old",
                model="motion",
                n=len(ids),
                eligible=len(np.unique(z["r"][current])),
                hits=len(good),
                false=len(ids) - len(good),
                forecast=peak[ids].mean(),
                base_hits=hit[ids, expected[ids].argmax(1)].sum(),
                rate=len(good) / len(ids),
                median=np.median(u["lag"][current[good]]) / 64,
                one=(u["lag"][current[good]] >= 64).sum(),
                **stat((raw[ids] == top[ids]).astype(float)),
            )
        )

        def score(a, y):
            return ((a - y) ** 2).sum(1) + (a.sum(1) - y.sum(1)) ** 2

        age = t["lag"][prev]
        evidence = np.flatnonzero(np.ones_like(age))
        for label, g in dict(
            all=evidence, guard=evidence[guard], quick=evidence[age < 64], slow=evidence[age >= 64]
        ).items():
            stat = bootstrap(d, z["r"][current[g]])
            for model, prior in (
                ("direct", "old"),
                ("motion", "old"),
                ("motion", "static"),
                ("mix", "motion"),
                ("mean", "old"),
                ("mean", "motion"),
                ("timed", "old"),
                ("motion", "timed"),
                ("count", "timed"),
                ("sides", "count"),
                ("victims", "sides"),
                ("motion", "victims"),
            ):
                for kind, mask in (("both", True), ("recovery", rate), ("extension", ~rate)):
                    target = hit & mask
                    a = table[prior] * mask
                    b = table[model] * mask
                    delta = score(a, target)[g]
                    cost = score(b, target)[g]
                    rows.append(
                        dict(
                            split=s,
                            scope=label,
                            task=kind,
                            ref=prior,
                            model=model,
                            n=len(g),
                            actual=target[g].sum(),
                            named=named[g].sum(),
                            hits=target[g, b[g].argmax(1)].sum(),
                            base_hits=target[g, a[g].argmax(1)].sum(),
                            base=delta.mean(),
                            score=cost.mean(),
                            **stat(delta - cost),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "topazrefresh.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and ref=='old' and model=='motion' and task=='both'").to_string(index=False))


if __name__ == "__main__":
    main()
