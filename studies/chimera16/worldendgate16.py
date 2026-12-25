"""Competing no-plant endings in development, with one spectator call per round."""

import numpy as np
import pandas as pd
from history16 import development
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldrotategate16 import main as run


def labels(d, t, r):
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        z = f["events"]
    deaths = z[(z[:, 5] == 1) & (z[:, 3] >= 0)]
    dead = np.zeros((len(d), 10), bool)
    dead[deaths[:, 0], deaths[:, 3]] = True
    t_out, ct_out = dead[ids].reshape(len(r), 2, 5).all(2).T
    timer = d.seconds.to_numpy()[r] * 64 + t["lag"] + t["remaining"] == 115 * 64
    return t_out, ct_out, timer


def main():
    rows = []
    alerts = []
    strata = []
    t = core()
    d = development()[0]
    exposure = {}

    def observe(old, u, s, v, line, ready, peer):
        # Screened rays and flash readiness are spectator proxies only.
        n = len(old)
        seen = np.zeros((n, 10, 10), bool)
        seen[u, s, v] = line[:, 2] & ready
        incoming = seen[:, 5:, :5].transpose(0, 2, 1)
        outgoing = seen[:, :5, 5:]
        cover = (outgoing.sum(1)[:, None, :] - outgoing) > 0
        for name, carrier in [
            ("carrier", old[:, :5, 15]),
            ("peer", np.take_along_axis(old[:, :, 15], peer, axis=1)[:, :5]),
        ]:
            mask = (carrier > 0) & (old[:, :5, 5] > 0)
            risk = incoming & mask[:, :, None]
            exposure[name] = np.c_[
                mask.any(1), risk.sum((1, 2)), (risk & cover).sum((1, 2)), (risk & ~outgoing).sum((1, 2))
            ]

    def evaluate(
        split,
        meta,
        g,
        r,
        tick,
        use,
        fold,
        w,
        context,
        extra,
        target,
        prob,
        by_path,
        access,
        diff,
        goal,
        lead,
        y,
        winner,
        generic,
        thin,
    ):
        n = len(g)
        ix = np.arange(n)
        planted = goal.any(1)
        tout, ctout, clock = labels(d, t, r)
        no = ~planted
        timer = no & ~tout & ~ctout
        print(split, "no plant", [(use & no & a).sum() for a in [tout, ctout, timer, timer & clock]], flush=True)
        assert (timer[use] == (clock & no)[use]).all()
        assert (ctout[use & no] == y[use & no]).all() and not (use & no & tout & ctout).any()
        order = np.lexsort((r, tick, g))

        def first(mask):
            ids = order[mask[order]]
            return ids[np.unique(g[ids], return_index=True)[1]]

        initial = first(use)
        design = np.c_[context, extra[ix, target]]
        state = np.concatenate([np.broadcast_to(context[:, None, :], (*prob.shape, context.shape[1])), extra], 2)
        b = fit(design, y * 0.998 + 0.001, ix, w * planted, True, pen=30)[fold]
        plantwin = expit(np.einsum("nmk,nk->nm", state, b))

        def compete(separate, placebo=False, pen=30, pooled=False, feature=None):
            # T elimination is the reference category in the split model.
            flags = [ctout & no] + ([timer] if separate else [])
            if pooled:
                flags = []
            if placebo:
                # Reassign the two competing labels together at round level.
                rounds, inv = np.unique(g, return_inverse=True)
                # Independent of all outcomes, approximately matching class counts.
                shuffled = np.random.default_rng(1711).choice(3, len(rounds), p=[0.73, 0.15, 0.12])
                flags = [no & (shuffled[inv] == k) for k in [1, 2]]
            extra_site = np.concatenate([diff, diff[:, :, ::-1]], 3)
            level = np.concatenate([access, access[:, ::-1]], 2)
            local = np.concatenate([np.broadcast_to(level[:, None], extra_site.shape), extra_site], 3)
            common = state[:, :, : context.shape[1] + 3]
            path = np.concatenate([np.broadcast_to(common[:, :, None], (*local.shape[:3], common.shape[2])), local], 3)
            if feature is not None:
                path = np.concatenate(
                    [path, np.broadcast_to(exposure[feature][:, None, None, :], (*path.shape[:3], 4))], 3
                )
            x = path[ix, target]
            count = 2 + len(flags)
            a = np.zeros((n, count, x.shape[2] + len(flags) * design.shape[1]))
            a[:, :2, : x.shape[2]] = x
            for k in range(len(flags)):
                start = x.shape[2] + k * design.shape[1]
                a[:, 2 + k, start : start + design.shape[1]] = design
            truth = np.column_stack([goal, *flags])
            assert (truth[use].sum(1) <= 1).all()
            beta = fit(a.reshape(n * count, -1), truth.ravel(), np.repeat(ix, count), w, True, pen=pen)[fold]
            intensity = np.exp(np.einsum("nmjk,nk->nmj", path, beta[:, : x.shape[2]]))
            if pooled:
                return intensity / (1 + intensity.sum(2, keepdims=True)), None
            other = np.exp(np.einsum("nmk,njk->nmj", state, beta[:, x.shape[2] :].reshape(n, len(flags), -1)))
            denom = 1 + intensity.sum(2) + other.sum(2)
            z = intensity / denom[:, :, None]
            return z, other[:, :, 0] / denom

        old = (by_path * prob[:, :, None]).sum(1)
        forecasts = {"base": old}
        wins = {"site": winner, "generic": generic}
        for name, flag in [("sides", False), ("split", True)]:
            z, ctloss = compete(flag)
            if flag:
                b0 = fit(np.c_[design, planted], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
                raw = np.einsum("nmk,nk->nm", state, b0[:, :-1])
                wins["blend_plant"] = (prob * (expit(raw) + z.sum(2) * (expit(raw + b0[:, [-1]]) - expit(raw)))).sum(1)
            forecasts[name] = (z * prob[:, :, None]).sum(1)
            wins[name] = (prob * (ctloss + z.sum(2) * plantwin)).sum(1)
        for key, placebo, pen in [("placebo", True, 30), ("weak", False, 10), ("strong", False, 60)]:
            z, _ = compete(True, placebo, pen)
            forecasts[key] = (z * prob[:, :, None]).sum(1)
        pairs = []
        for pen, name in [(10, "weak"), (30, "split"), (60, "strong"), (32, "check")]:
            z, _ = compete(True, pen=pen, pooled=True)
            if pen == 32:
                np.testing.assert_allclose(z[use], by_path[use], atol=1e-6)
                continue
            forecasts["pool" + name] = (z * prob[:, :, None]).sum(1)
            if pen != 30:
                z, _ = compete(True, True, pen)
                forecasts["fake" + name] = (z * prob[:, :, None]).sum(1)
                pairs.append((name, "fake" + name))
            pairs.append((name, "pool" + name))
        for feature in exposure:
            z, _ = compete(True, pen=10, feature=feature)
            forecasts[feature] = (z * prob[:, :, None]).sum(1)
            # Refit the Site winner regression with the same risk terms.
            features = exposure[feature]
            b1 = fit(np.c_[design, features], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            raw = np.einsum("nmk,nk->nm", state, b1[:, :-4]) + (features * b1[:, -4:]).sum(1)[:, None]
            wins[feature] = (prob * expit(raw)).sum(1)
        pairs.extend([("carrier", "weak"), ("carrier", "peer")])
        scores = {}
        policies = {}
        for name, est in forecasts.items():
            err = est - goal
            scores[name] = np.c_[np.sum(err**2, 1) + err.sum(1) ** 2, err.sum(1) ** 2]
            conf = est.max(1)
            for cutoff in [0.5, 0.65, 0.75, 0.85, 0.9]:
                ids = first(use & (conf >= cutoff))
                correct = goal[ids, est[ids].argmax(1)]
                if cutoff == 0.75:
                    if name in ("weak", "split"):
                        live, risk, cover, _ = exposure["carrier"][ids].T
                        bins = np.select(
                            [live == 0, risk == 0, cover < risk],
                            ["unavailable", "clear", "uncovered"],
                            default="covered",
                        )
                        for bucket in np.unique(bins):
                            m = bins == bucket
                            j = ids[m]
                            strata.append(
                                dict(
                                    split=split,
                                    model=name,
                                    bucket=bucket,
                                    calls=len(j),
                                    expected=conf[j].sum(),
                                    correct=correct[m].sum(),
                                    t_out=tout[j].dot(no[j].astype(int)),
                                    ct_out=(ctout[j] & no[j]).sum(),
                                    other=timer[j].sum(),
                                    wrong_site=(planted[j] & ~correct[m]).sum(),
                                )
                            )
                    policy = np.zeros((n, 3))
                    policy[initial[np.searchsorted(g[initial], g[ids])]] = np.c_[
                        correct, ~correct, correct & (lead[ids] >= 320)
                    ]
                    policies[name] = policy
                seconds = lead[ids[correct]] / 64
                alerts.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        rounds=len(initial),
                        plants=planted[initial].sum(),
                        calls=len(ids),
                        expected=conf[ids].sum(),
                        hits=correct.sum(),
                        wrong_site=sum(planted[ids] & ~correct),
                        t_out=sum(no[ids] & tout[ids]),
                        ct_out=sum(no[ids] & ctout[ids]),
                        other=sum(timer[ids]),
                        median_s=np.median(seconds),
                        five_s=sum(seconds >= 5),
                    )
                )
        compare(
            rows,
            meta,
            g,
            np.isin(ix, initial),
            16,
            "calls75",
            split,
            policies,
            pairs + [("split", "base"), ("split", "placebo")],
            ["hit_rate", "error_rate", "five_seconds"],
        )
        for scope, mask in [("all", use), ("initial", np.isin(ix, initial)), ("deep", use & ~thin)]:
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                scope,
                split,
                scores,
                pairs
                + [
                    ("split", "base"),
                    ("sides", "base"),
                    ("split", "sides"),
                    ("split", "placebo"),
                    ("weak", "split"),
                    ("strong", "split"),
                ],
                ["plant_site", "plant"],
            )
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                scope,
                split,
                {k: ((v - y) ** 2)[:, None] for k, v in wins.items()},
                [(a, b0) for a in ["sides", "split", "blend_plant"] for b0 in ["site", "generic"]]
                + [("carrier", "site"), ("carrier", "peer")],
                ["win"],
            )

    run(evaluate, observe)
    pd.DataFrame(strata).to_csv(OUT / "worldendgate16_cover.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldendgate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldendgate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
