"""Separate damaging gunfire, other gunfire and unanswered deaths after silence. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldquiet16 import main as run


def main():
    rows = []
    calls = []

    def study(
        keys, events, t, h, k, quiet, later, variants, players, peak, aim, access, projected, rev, shot, step, alt
    ):
        n = len(keys)
        death = np.full((n, 10), 999)
        hurt = death.copy()
        fired = death.copy()
        fired[h, k] = later
        for q, key in enumerate(keys):
            lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = events[lo:hi].T
            dt = stamp - t["tick"][q] - 16
            legal = (dt > 0) & (dt <= 48) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
            hit = legal & (kind == 0) & (dmg > 0) & (dt >= fired[q, src.clip(min=0)])
            dead = legal & (kind == 1)
            np.minimum.at(hurt[q], src[hit], dt[hit])
            np.minimum.at(death[q], dst[dead], dt[dead])
        fire = later <= 48
        landed = hurt[h, k] <= 48
        killed = death[h, k] <= 48
        truth = np.c_[landed, fire & ~landed, ~fire & killed, ~fire & ~killed]
        assert (truth.sum(1) == 1).all()
        # Incoming aim and outgoing alignment refer to the same live matchup.
        inbound = aim[rev] * access[rev]
        risk = np.c_[
            peak(inbound * shot[rev]),
            peak(inbound * step[rev]),
            peak(inbound * (1 - aim)),
            peak(inbound * aim),
            peak(aim[rev] * projected[rev]),
            peak(inbound * ~access),
        ]
        history = variants["history"]
        models = {name: variants[name] for name in ["quiet", "history", "wrong", "solo"]}
        models.update(incoming=np.c_[history, risk], swap=np.c_[history, risk[alt]])

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            scores = {}
            preds = {}
            seen = use[h] & quiet
            conversion = {}
            for name, x in {**models, "direct": history}.items():

                def binary(label, mask, x=x):
                    tr = np.flatnonzero(quiet & mask)
                    co = np.vstack(
                        [
                            fit(x[tr], label[tr], np.arange(len(tr)), w[l : l + 6, h[tr]], True, pen=32)
                            for l in range(0, len(w), 6)
                        ]
                    )
                    return expit((x * co[fold[h]]).sum(1))

                if name == "direct":
                    phit = binary(landed, quiet)
                    pother = binary(fire, ~landed)
                    pf = phit + (1 - phit) * pother
                    ph = phit / pf
                else:
                    pf = binary(fire, quiet)
                    ph = binary(landed, fire)
                pdie = binary(killed, ~fire)
                conversion[name] = (players(quiet * fire * (ph - landed) ** 2) / players(quiet & fire).clip(1))[:, None]
                est = np.c_[pf * ph, pf * (1 - ph), (1 - pf) * pdie, (1 - pf) * (1 - pdie)]
                np.testing.assert_allclose(est.sum(1), 1)
                preds[name] = est
                err = (est - truth) ** 2
                per = np.c_[err.sum(1), err[:, :3], (pf - fire) ** 2]
                scores[name] = np.column_stack([players(quiet * col) / players(quiet).clip(1) for col in per.T])
                for j, result in enumerate(["damage", "other_fire", "death"]):
                    for cutoff in [0.05, 0.1, 0.2, 0.35, 0.5]:
                        flag = seen & (est[:, j] >= cutoff)
                        good = flag & truth[:, j]
                        lead = [hurt[h, k], later, death[h, k]][j][good]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                event=result,
                                threshold=cutoff,
                                reads=seen.sum(),
                                events=(seen & truth[:, j]).sum(),
                                calls=flag.sum(),
                                expected=est[flag, j].sum(),
                                hits=good.sum(),
                                errors=(flag & ~truth[:, j]).sum(),
                                median_s=np.median(lead) / 64 if len(lead) else np.nan,
                                quarter_s=(lead >= 16).sum(),
                            )
                        )
                print(split, name, flush=True)
            tests = [("incoming", key) for key in models if key != "incoming"] + [
                ("history", "quiet"),
                ("history", "wrong"),
            ]
            tests.extend([("direct", "history"), ("history", "solo")])
            compare(
                rows,
                meta,
                g,
                use & (players(quiet & fire) > 0),
                16,
                "given_fire",
                split,
                conversion,
                tests,
                ["conversion"],
            )
            compare(
                rows,
                meta,
                g,
                use & (players(quiet) > 0),
                16,
                "quiet",
                split,
                scores,
                tests,
                ["joint", "damage", "other_fire", "death", "fire"],
            )

            def state(z):
                return np.column_stack([players(quiet * col * (1 - 2 * (k // 5))) for col in z[:, :3].T])

            values = {"site": ((winner - y) ** 2)[:, None]}
            for width in [2, 3]:
                design = np.c_[context, extra[np.arange(n), target], state(truth)[:, :width]]
                co = fit(design, y * 0.998 + 0.001, np.arange(n), w, True, pen=30)[fold]
                cut = context.shape[1]
                raw = (context * co[:, :cut]).sum(1)[:, None] + np.einsum("nmk,nk->nm", extra, co[:, cut:-width])
                for key, z in preds.items():
                    shift = (state(z)[:, :width] * co[:, -width:]).sum(1)
                    value = (prob * expit(raw + shift[:, None])).sum(1)
                    values[key + str(width)] = ((value - y) ** 2)[:, None]
            tests = [
                (key + suffix, "site") for key in ["incoming", "history", "swap", "direct"] for suffix in ["2", "3"]
            ] + [("incoming3", "swap3"), ("incoming3", "incoming2")]
            compare(rows, meta, g, use, 16, "all", split, values, tests, ["win"])

        return score

    run(study)
    pd.DataFrame(rows).to_csv(OUT / "worldquietvalue16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldquietvalue16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
