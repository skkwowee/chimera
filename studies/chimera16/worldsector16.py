"""Competing turns across clusters of nearby enemy bearings. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldorient16 import main as run


def main():
    rows = []
    calls = []

    def sectors(n, h, s, vec, finish, target, stamp, design):
        keys, obs, size = np.unique(h * 10 + s, return_inverse=True, return_counts=True)
        rep = keys // 10
        idx = np.arange(len(h))
        assert (np.diff(obs) >= 0).all() and size.max() <= 5
        # Connect bearings within 15 degrees and use transitive components.
        root = idx.copy()
        pairs = []
        for shift in range(1, 5):
            x = idx[:-shift]
            y = x + shift
            match = (obs[x] == obs[y]) & ((vec[x] * vec[y]).sum(1) >= np.cos(np.pi / 12))
            pairs.append((x[match], y[match]))
        for _ in range(5):
            for x, y in pairs:
                np.minimum.at(root, y, root[x])
                np.minimum.at(root, x, root[y])
        unique, cluster, mult = np.unique(root, return_inverse=True, return_counts=True)
        owner = obs[unique]
        assert (owner[cluster] == obs).all()
        best = np.full(len(keys), 999.0)
        np.minimum.at(best, obs, np.where(target, finish, 999.0))
        tied = target & (finish == best[obs])
        pick = np.full(len(keys), len(h))
        np.minimum.at(pick, obs[tied], idx[tied])
        chosen = idx == pick[obs]
        truth = np.bincount(cluster, chosen, minlength=len(unique))
        shared = mult[cluster] > 1
        hit = stamp <= 128

        def readsum(z):
            return np.bincount(h, z, minlength=n)

        def byobs(z):
            return np.bincount(obs, z, minlength=len(keys))

        def pool(z):
            return np.bincount(cluster, z, minlength=len(unique))

        def score(split, meta, g, use, w, fold, *args):
            test = use & (readsum(np.ones(len(h))) > 0)
            losses = {}

            def evaluate(name, pr):
                q = pool(pr)
                total = byobs(pr)
                assert total.max() <= 1.000001
                no = (total - (best < 999)) ** 2
                losses[name] = np.c_[
                    np.bincount(rep, no, minlength=n) + np.bincount(rep[owner], (q - truth) ** 2, minlength=n),
                    readsum((pr - chosen) ** 2) + np.bincount(rep, no, minlength=n),
                    readsum((q[cluster] - target) ** 2),
                ]
                return q[cluster]

            def predict(z, label, grp, reads):
                co = np.vstack([fit(z, label, grp, w[b : b + 4, reads], True, pen=32) for b in range(0, len(w), 4)])
                return (z * co[fold[reads[grp]]]).sum(1)

            for key in ["base", "full", "peer"]:
                x = design[key]
                pooled = np.full((len(unique), x.shape[1]), -np.inf)
                np.maximum.at(pooled, cluster, x)
                z = np.c_[pooled, mult - 1]
                odds = np.exp(predict(z, truth, owner, rep))
                q = odds / (1 + np.bincount(owner, odds)[owner])
                active = evaluate(key, q[cluster] / mult[cluster])
                if key != "full":
                    continue
                raw = np.exp(predict(x, chosen, obs, rep))
                race = evaluate("race", raw / (1 + byobs(raw)[obs]))
                binary = expit(predict(x, chosen, idx, h))
                evaluate("independent", binary / np.maximum(1, byobs(binary)[obs]))
                direct = expit(predict(x, hit, idx, h))
                # Estimate damage conditional on whether the observer turns into this cluster.
                actual = truth[cluster]
                aug = np.c_[x, 2 * actual - 1]
                beta = np.vstack([fit(aug, hit, idx, w[b : b + 4, h], True, pen=32) for b in range(0, len(w), 4)])[
                    fold[h]
                ]
                eta = (x * beta[:, :-1]).sum(1)
                lo = expit(eta - beta[:, -1])
                gain = expit(eta + beta[:, -1]) - lo
                scores = {}
                for model, risk in {"direct": direct, "sector": lo + gain * active, "race": lo + gain * race}.items():
                    scores[model] = np.c_[readsum((risk - hit) ** 2), readsum(shared * (risk - hit) ** 2)]
                    peak = np.zeros(n)
                    np.maximum.at(peak, h, risk)
                    top = np.full(n, len(h))
                    np.minimum.at(top, h, np.where(risk == peak[h], idx, len(h)))
                    for cutoff in [0.05, 0.1, 0.2]:
                        flag = test & (peak >= cutoff)
                        picks = top[flag]
                        good = picks[hit[picks]]
                        lead = (stamp[good] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                model=model,
                                threshold=cutoff,
                                reads=test.sum(),
                                pairs=use[h].sum(),
                                shared=(use[h] & shared).sum(),
                                turns=(use[h] & chosen).sum(),
                                shared_turns=(use[h] & chosen & shared).sum(),
                                targets=(use[h] & target).sum(),
                                event_reads=(test & (readsum(hit) > 0)).sum(),
                                calls=len(picks),
                                expected=peak[flag].sum(),
                                hits=len(good),
                                errors=len(picks) - len(good),
                                median_s=np.median(lead) if len(lead) else np.nan,
                                half_s=(lead >= 0.5).sum(),
                            )
                        )
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "turn",
                split,
                losses,
                [("full", k) for k in ["race", "independent", "base", "peer"]] + [("race", "independent")],
                ["sector", "nearest", "overlap"],
            )
            compare(
                rows,
                meta,
                g,
                test,
                16,
                "damage",
                split,
                scores,
                [("sector", "direct"), ("race", "direct"), ("sector", "race")],
                ["all", "shared"],
            )
            print(split, flush=True)

        return score

    run(sectors)
    pd.DataFrame(rows).to_csv(OUT / "worldsector16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldsector16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
