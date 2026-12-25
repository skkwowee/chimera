"""Ablate opponent gunfire, steps and projected access for survivor damage. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, fit
from worldproject16 import project
from worldsurvivor16 import main as run


def main():
    rows = []
    calls = []
    hitcalls = []

    def study(d, r, t, old, now, u, s, v, wall, ready, aim, attacker, cue, strongest, a, b):
        n = len(r)
        ix = np.arange(n)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        smoke = clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25))
        fog = obscured(smoke, u, eye[u, s], body[u, v])
        rays = project(d, r, old, now, now, u, s, v)
        np.testing.assert_array_equal(wall[:, 2], rays[:, 0])
        shot, steps = cue[u, s].T
        swapped = np.c_[strongest(aim * shot[attacker]), strongest(aim * steps[attacker])]

        def access(k, screen):
            line = rays[:, 0] & ready
            next_line = rays[:, k] & ready
            if screen:
                line &= ~fog
                next_line &= ~fog
            return np.c_[
                strongest(line * aim),
                strongest(line * shot),
                strongest(next_line),
                strongest(next_line * aim),
                strongest(next_line * shot),
                strongest(next_line * steps),
            ]

        clear = access(1, True)
        dry = access(1, False)
        peer = access(3, True)
        # Continuous alignment is exp(-angle/15). Allow different risk around the crosshair.
        angle = strongest(aim * wall[:, 2] * ready)
        bins = np.column_stack([angle > np.exp(-k / 15) for k in [2, 5, 10, 20, 45]])
        # Damage labels and first impact tick from the demo, including lethal gun hits.
        ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            events = f["events"]
        tick = np.full((n, 10), 999)
        for h, key in enumerate(ids):
            lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = events[lo:hi].T
            delta = stamp - t["tick"][h]
            legal = (
                (delta > 16)
                & (delta <= 32)
                & (gun == 1)
                & (kind == 0)
                & (dmg > 0)
                & (src >= 0)
                & (dst >= 0)
                & (src // 5 != dst // 5)
            )
            np.minimum.at(tick[h], dst[legal], delta[legal])
        hit = tick[a, b] <= 32

        def evaluate(split, meta, g, use, w, fold, x, label, context, extra, target, prob, y, winner):
            base = x[:, :-2]
            choices = {
                "full": x,
                "silent": base,
                "gun": x[:, :-1],
                "steps": np.c_[base, x[:, -1]],
                "wrong": np.c_[base, swapped],
                "clear": np.c_[x, clear],
                "dry": np.c_[x, dry],
                "peer": np.c_[x, peer],
                "bins": np.c_[x, bins],
                "both": np.c_[x, bins, clear],
            }

            def aggregate(z):
                return np.bincount(a, z, minlength=n) / np.bincount(a, minlength=n)

            scores = {}
            preds = {}
            test = use[a]
            for name, z in choices.items():
                co = np.vstack(
                    [fit(z, label, np.arange(len(a)), w[k : k + 6, a], True, pen=32) for k in range(0, len(w), 6)]
                )
                pr = expit((z * co[fold[a]]).sum(1))
                preds[name] = pr
                scores[name] = aggregate((pr - label) ** 2)[:, None]
                for cutoff in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
                    flag = test & (pr >= cutoff)
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=test.sum(),
                            events=label[test].sum(),
                            calls=flag.sum(),
                            expected=pr[flag].sum(),
                            hits=label[flag].sum(),
                            errors=(flag & ~label).sum(),
                        )
                    )
            tests = [("full", k) for k in ["silent", "gun", "steps", "wrong"]] + [
                ("gun", "silent"),
                ("steps", "silent"),
                ("clear", "dry"),
                ("clear", "peer"),
                ("clear", "full"),
                ("bins", "full"),
                ("both", "full"),
                ("both", "bins"),
            ]
            compare(rows, meta, g, use, 16, "players", split, scores, tests, ["hurt"])
            gun_scores = {}
            for name in ["silent", "gun", "steps", "full", "wrong", "clear", "dry", "peer"]:
                z = choices[name]
                co = np.vstack(
                    [fit(z, hit, np.arange(len(a)), w[k : k + 6, a], True, pen=32) for k in range(0, len(w), 6)]
                )
                pr = expit((z * co[fold[a]]).sum(1))
                gun_scores[name] = aggregate((pr - hit) ** 2)[:, None]
                for cutoff in [0.1, 0.2, 0.3, 0.5, 0.65, 0.75]:
                    flag = test & (pr >= cutoff)
                    good = flag & hit
                    lead = (tick[a[good], b[good]] - 16) / 64
                    hitcalls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=test.sum(),
                            events=hit[test].sum(),
                            calls=flag.sum(),
                            expected=pr[flag].sum(),
                            hits=good.sum(),
                            errors=(flag & ~hit).sum(),
                            median_s=np.median(lead) if len(lead) else np.nan,
                            eighth_s=(lead >= 0.125).sum(),
                        )
                    )
            compare(rows, meta, g, use, 16, "impact", split, gun_scores, tests[:9], ["gun_damage"])

            # Does damage to the carrier or the recent killer carry extra value?
            def state(z):
                sides = np.bincount(2 * a + b // 5, z, minlength=2 * n).reshape(n, 2)
                return np.c_[
                    sides,
                    np.bincount(a, z * old[a, b, 15], minlength=n),
                    np.bincount(a, z * x[:, 6] * (1 - 2 * (b // 5)), minlength=n),
                ]

            vals = {"site": ((winner - y) ** 2)[:, None]}
            for count in [2, 4]:
                design = np.c_[context, extra[ix, target], state(label)[:, :count]]
                co = fit(design, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
                cut = context.shape[1]
                raw = (context * co[:, :cut]).sum(1)[:, None] + np.einsum("nmk,nk->nm", extra, co[:, cut:-count])
                for name in ["full", "both"]:
                    shift = (state(preds[name])[:, :count] * co[:, -count:]).sum(1)
                    win = (prob * expit(raw + shift[:, None])).sum(1)
                    vals[name + str(count)] = ((win - y) ** 2)[:, None]
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "all",
                split,
                vals,
                [(k, "site") for k in vals if k != "site"] + [("both4", "both2")],
                ["win"],
            )
            print(split, "cue", flush=True)

        return evaluate

    run(study)
    pd.DataFrame(hitcalls).to_csv(OUT / "worldsurvivorcue16_impacts.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldsurvivorcue16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldsurvivorcue16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
