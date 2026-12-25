"""Forecast an ordered return kill before either kill occurs. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldrotategate16 import main as run


def main():
    rows = []
    calls = []
    t = core()

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        ix = np.arange(n)

        def total(x):
            return np.bincount(u, x, minlength=n)

        def path(x):
            return np.bincount(i, x, minlength=len(u))

        trade = s[i] == v[j]
        same = s[i] == s[j]
        reply = s[i] // 5 != s[j] // 5
        assert (reply[trade]).all()
        obs = first[i] & second[j]
        assert (dt[j[obs]] > dt[i[obs]]).all()
        truth = total(path(obs & trade))
        sign = np.where(s < 5, 1.0, -1.0)
        outcome = total(path(obs & trade) * sign)
        observed = total(path(obs & reply & ~trade))
        role = np.column_stack([reply, same, trade])
        train = first[i]
        h, grp = np.unique(i[train], return_inverse=True)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        fog = obscured(
            clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25)), u, eye[u, s], body[u, v]
        )
        clear = wall[:, 2] & ready & ~fog
        near = np.exp(-np.linalg.norm(now[u, s, :3] - now[u, v, :3], axis=1) / 650)
        contact = np.c_[near, aim, clear, clear * aim, clear[rev] * aim[rev], now[u, s, 5] / 100]
        idx = np.full((n, 10, 10), -1)
        idx[u, s, v] = np.arange(len(u))
        peer = rotate(old[:, :, 5] > 0)
        wrong = idx[u, s, peer[u, v]]
        assert (wrong >= 0).all()
        cas = lookup[v[i], v[j]]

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
            def head(x):
                return fit(x, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]

            fixed = extra[:, 0]
            direct = np.c_[context, fixed]
            simple = expit((direct * head(direct)).sum(1))
            mat = np.c_[context, extra[ix, target], outcome]
            beta = head(mat)
            k = context.shape[1]
            raw = (context * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, beta[:, k:-1])
            scores = {}
            wins = {"direct": simple, "site": winner}

            def assess(name, z):
                stop = p / (1 + path(z))
                joint = stop[i] * z
                np.testing.assert_allclose(stop + path(joint), p, atol=1e-8)
                tr = total(path(joint * trade))
                other = total(path(joint * (reply & ~trade)))
                mass = np.zeros_like(prob)
                mass[:, 0] = 1 - total(p)
                np.add.at(mass, (u, 1 + v), stop)
                np.add.at(mass, (u[i], cas), joint)
                np.testing.assert_allclose(mass.sum(1), 1)
                if name == "base":
                    np.testing.assert_allclose(prob, mass, atol=1e-8)
                aux = forecast(extra, prob=mass)
                if name == "base":
                    np.testing.assert_allclose(aux, winner)
                val = (expit(raw) * mass).sum(1)
                a = i[trade]
                logits = raw[u[a], cas[trade]]
                shift = expit(logits + sign[a] * beta[u[a], -1]) - expit(logits)
                val += np.bincount(u[a], joint[trade] * shift, minlength=n)
                assert ((val >= 0) & (val <= 1)).all()
                wins[name] = val
                wins[name + "_aux"] = aux
                exact = (
                    total(path((joint - obs) ** 2) + (stop - (first & ~(total(second) > 0)[u])) ** 2)
                    + (total(p) - total(first)) ** 2
                )
                scores[name] = np.c_[(tr - truth) ** 2, (other - observed) ** 2, exact, (aux - y) ** 2, (val - y) ** 2]
                peaks = pd.Series(tr[use]).groupby(g[use]).max().sort_values(ascending=False).to_numpy()
                for f in [0.05, 0.1]:
                    budget = round(f * len(peaks))
                    cut = peaks[budget - 1]
                    cand = np.flatnonzero(use & (tr >= cut))
                    seq = cand[np.argsort(t["tick"][cand], kind="stable")]
                    _, ind = np.unique(g[seq], return_index=True)
                    sel = seq[ind]
                    assert len(sel) == budget
                    good = sel[truth[sel] > 0]
                    lead = total(first * dt)[good] - 16
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            coverage=f,
                            rounds=len(peaks),
                            calls=budget,
                            expected=tr[sel].sum(),
                            hits=len(good),
                            errors=budget - len(good),
                            other=observed[sel].sum(),
                            half_s=sum(lead >= 32),
                            median_s=np.median(lead) / 64 if len(good) else np.nan,
                        )
                    )

            assess("base", rate)
            for name, c in [("role", None), ("contact", contact), ("swap", contact[wrong])]:
                a = np.c_[edge[j[train]], role[train]]
                if c is not None:
                    a = np.c_[a, c[j[train]] * trade[train, None]]
                co = np.vstack(
                    [fit(a, second[j[train]], grp, w[b : b + 6, u[h]], True, pen=32) for b in range(0, len(w), 6)]
                )
                coeff = co[fold[u]]
                k0 = edge.shape[1]
                eta = (edge * coeff[:, :k0]).sum(1)[j]
                for l, flag in enumerate(role.T):
                    eta += flag * coeff[i, k0 + l]
                if c is not None:
                    eta[trade] += (c * coeff[:, k0 + 3 :]).sum(1)[j[trade]]
                assess(name, np.exp(eta))
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "ordered",
                split,
                scores,
                [("contact", "base"), ("role", "base"), ("contact", "role"), ("contact", "swap")],
                ["trade", "other_reply", "sequence", "winner_aux", "winner"],
            )
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "round",
                split,
                {k: ((value - y) ** 2)[:, None] for k, value in wins.items()},
                [("contact", k) for k in ["direct", "site", "contact_aux"]] + [("base", "site")],
                ["winner"],
            )
            print(split, use.sum(), truth[use].sum(), observed[use].sum(), flush=True)

        return score

    run(chain=chain)
    pd.DataFrame(rows).to_csv(OUT / "worldordertrade16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldordertrade16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
