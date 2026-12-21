"""Which postplant gains survive conditioning, sampling and cue controls?

Compare direct to scenario values with the same objective inputs. Test
omitting kits or active defuse separately, and estimate plant age from
the round clock alone. Within-side and wrong-side baselines retain the
total rate of a next kill. Keep only info through the observed death.
Development. Weights never enter prediction. All model fits use windows.
"""

import numpy as np
import pandas as pd
from gapcornercheck16 import distribute
from gapcornerfit16 import aggregate
from gapobject16 import fit, inputs
from gapreplytiming16 import timeline
from history16 import OUT, development, load_forecasts


def predict(d, n, r, t, forms, live, post, split):
    use = (r >= n) == (split == "extra")
    idx = r[use]
    count = live[use].sum(1)
    share = np.minimum(1, 2 / count.clip(min=1))
    gear = forms["gear"]
    age = forms["age"]
    # Compare the same hinge expansion with a generic late-round clock.
    guess = np.maximum(0, (gear[:, :, 0] - 90)) * post[:, None]
    ablations = dict(
        kit=np.concatenate([age, gear[:, :, -2:-1]], axis=2),
        defusing=np.concatenate([age, gear[:, :, -1:]], axis=2),
        guess=np.concatenate(
            [forms["roster"], guess[..., None], np.maximum(0, guess - 20)[..., None], gear[:, :, -2:]], axis=2
        ),
    )
    out = fit(d, n, t, r, ablations, live, split)
    with np.load(OUT / f"gapobject-{split}-local.npz") as z:
        np.testing.assert_array_equal(idx, z["r"])
        for k in ("roster", "age", "gear", "access"):
            for stem in ("actual", "direct", "same_side", "neutral"):
                out[k + "_" + stem] = z[k + "_" + stem]
        v = z["gear_values"]
    with np.load(OUT / f"gapcornerfit-{split}-local.npz") as z:
        np.testing.assert_array_equal(idx, z["r"])
        for name in ("cues", "walls", "motion"):
            p = aggregate(idx, z["e"], z["b"], z[name], 10)
            out[name] = (v * p).sum(1)
        p = aggregate(idx, z["e"], z["b"], z["cues"], 10)
    for label, prob in distribute(p, live[use]).items():
        val = (v * prob).sum(1)
        if "gear_" + label in out:
            np.testing.assert_allclose(val, out["gear_" + label])
        out["gear_" + label] = val
    for name in ("gear", "roster"):
        base = out[name + "_direct"]
        out[name + "_inverse"] = base + share * (out[name + "_actual"] - base)
    out["phase"] = np.where(post[use], out["gear_actual"], out["roster_inverse"])
    out["phase_direct"] = np.where(post[use], out["gear_direct"], out["roster_direct"])
    return {k: q for k, q in out.items() if q.ndim == 1}


def scopes(d, t, idx, live, post, age):
    rd = d.iloc[idx].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    tick = d.seconds.to_numpy()[idx] * 64 + t["first_tick"][idx]
    count = live.reshape(-1, 2, 5).sum(2)
    active = post & (count.min(1) > 0)
    eq = (count[:, 0] == count[:, 1]) & (count[:, 0] <= 2)

    def rounds(mask):
        return mask / np.bincount(rd, mask)[rd].clip(min=1)

    def initial(mask):
        first = np.full(rd.max() + 1, np.inf)
        np.minimum.at(first, rd[mask], tick[mask])
        return tick == first[rd]

    all_rows = np.ones(len(rd), bool)
    return dict(
        windows=all_rows,
        rounds=rounds(all_rows),
        first=initial(all_rows),
        post=post,
        post_rounds=rounds(post),
        post_first=initial(post),
        both_alive=active,
        before20=active & (age < 20),
        after20=active & (age >= 20),
        no_small_equal=~eq,
        pre=~post,
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["first_tick"] > 0)
    forms, live, post, age, _ = inputs(d, t, r)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        y = d.win.to_numpy()[idx]
        pred = predict(d, n, r, t, forms, live, post, split)
        np.savez_compressed(OUT / f"gapobjectaudit-{split}-local.npz", r=idx, **pred)
        g = pd.factorize(d.series.iloc[idx])[0]
        m = g.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=10000)
        for scope, w in scopes(d, t, idx, live[use], post[use], age[use]).items():
            den = boot @ np.bincount(g, w)
            assert (den > 0).all()
            pairs = [
                ("gear_actual", ref)
                for ref in [
                    "roster_actual",
                    "gear_direct",
                    "age_actual",
                    "kit_actual",
                    "defusing_actual",
                    "guess_actual",
                    "gear_same_side",
                    "gear_neutral",
                    "motion",
                    "walls",
                ]
            ]
            pairs.extend(
                [
                    ("gear_direct", "roster_direct"),
                    ("gear_inverse", "gear_direct"),
                    ("phase", "phase_direct"),
                    ("phase", "roster_actual"),
                    ("phase", "gear_actual"),
                ]
            )
            for key, ref in pairs:
                p, q = pred[key], pred[ref]
                err = (p - y) ** 2
                total = np.bincount(g, w * ((q - y) ** 2 - err))
                lo, hi = np.quantile(boot @ total / den, [0.025, 0.975])
                bins = np.minimum(9, (p * 10).astype(int))
                ece = abs(np.bincount(bins, w * (p - y))).sum() / w.sum()
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=(w > 0).sum(),
                        weight=w.sum(),
                        brier=np.average(err, weights=w),
                        gain=total.sum() / w.sum(),
                        low=lo,
                        high=hi,
                        improved=(total > 0).sum(),
                        ece=ece,
                        mean_move=np.average(abs(p - q), weights=w),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapobjectaudit.csv", index=False)
    print(out.query("split=='maps' and scope=='post'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
