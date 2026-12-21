"""Series-paired scoring of Teak GPU models. Development only.

Unit is one teammate death. First keeps the earliest such update per
round, breaking ties in row order. All-slot scores average over living
players per death. Helpers are scored individually in Blind and Help.
Start and end are sums over 21 and four squared class errors. Positive
gain favors the model. Intervals condition on fixed predictions. Team
and map refits overlap. Balanced compares even rosters at update.
Prices are retrospective win rates by observed outcome, never inputs.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from teakbank16 import BANK, TASK
from teaknet16 import EXTRA, MAIN, SPLITS, TEST, path


def expand(w, p, q, v):
    return dict(
        win=w,
        start=p,
        end=q,
        open=1 - p[:, 20],
        enemy=p[:, 10:20].sum(1),
        own=p[:, :10].sum(1),
        ahead=q[:, 3],
        behind=q[:, 1],
        even=q[:, 2],
        **dict(zip(TASK, v.transpose(2, 0, 1), strict=True)),
    )


def read(t, s, key):
    with np.load(path(s, key)) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z = f["pred"].astype(float)
    if z.shape[1] == 1:
        return dict(win=z[:, 0])
    return expand(z[:, 0], z[:, 1:22], z[:, 22:26], z[:, 26:].reshape(-1, 10, len(TASK)))


def audit(t, d, s, rows, u):
    r = t["r"]
    v = expand(t["won"], np.eye(21)[t["start"]], np.eye(4)[t["outcome"]], t["targets"])
    controls = TEST + EXTRA if s == "strict" else ()
    p = {key: read(t, s, key) for key in MAIN + controls}
    pairs = [("roster", "chain"), ("direct", "chain"), ("raw", "chain"), ("friend", "chain")]
    more = [(key, "friend" if key.startswith("friend") else "chain") for key in controls]
    idx = first(r, t["clock"], -np.arange(len(r)))
    live = t["live"]
    even = live[:, :5].sum(1) == live[:, 5:].sum(1)
    a, h = t["a"], t["h"]

    def add(scope, label, ix, series_rows, cost, comp):
        boot = bootstrap(d, series_rows[ix])
        for ref, key in comp:
            if ref not in cost or key not in cost:
                continue
            b = cost[ref][ix]
            m = cost[key][ix]
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task=label,
                    ref=ref,
                    model=key,
                    n=len(ix),
                    base=b.mean(),
                    score=m.mean(),
                    **boot(b - m),
                )
            )

    for scope, k in dict(all=np.arange(len(r)), first=idx, balanced=np.flatnonzero(even)).items():
        for task in ("win", "start", "end", "open", "enemy", "own", "ahead", "behind", "even", *TASK[:6]):
            if scope != "all" and task not in ("win", "start", "end", "ahead", "death"):
                continue
            cost = {}
            for key, m in p.items():
                if task not in m:
                    continue
                err = (v[task] - m[task]) ** 2
                if task in TASK:
                    err = (err * live).sum(1) / live.sum(1)
                if err.ndim == 2:
                    err = err.sum(1)
                cost[key] = err
            add(scope, task, k, r, cost, pairs + (more if scope == "all" or task == "win" else []))
        for key in MAIN:
            pr = p[key]["win"][k]
            y = v["win"][k]
            err = np.bincount((10 * pr).astype(int).clip(max=9), pr - y)
            loss = -np.log(np.where(y, pr, 1 - pr).clip(1e-7, 1))
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task="cal",
                    model=key,
                    n=len(k),
                    base=y.mean(),
                    score=pr.mean(),
                    ece=abs(err).sum() / len(k),
                    nll=loss.mean(),
                    accuracy=((pr >= 0.5) == y).mean(),
                )
            )
        if scope == "all":
            for y in range(4):
                flag = k[t["outcome"][k] == y]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task="state",
                        model=str(y),
                        n=len(flag),
                        base=t["won"][flag].mean(),
                        score=p["chain"]["end"][:, y].mean(),
                        observed=len(flag) / len(k),
                    )
                )
    for task in TASK:
        truth = v[task][a, h]
        pred = {key: val[task][a, h] for key, val in p.items() if task in val}
        checks = [("raw", "chain"), ("friend", "chain")] + more
        if s == "strict":
            old = dict(
                link="touch_lane_link",
                trade="via_lane_trade",
                survive="via_lane_survive",
                lost="via_lane_lost",
                fire="p_react",
                death="p_risk",
                later="via_lane_warning",
            )
            if task in old:
                pred["ebony"] = u[old[task]]
                checks.append(("ebony", "friend"))
        cost = {key: (pr - truth) ** 2 for key, pr in pred.items()}
        for scope, mask in dict(help=np.arange(len(a)), blind=np.flatnonzero(u["blind"])).items():
            add(scope, task, mask, r[a], cost, checks)
    if s != "strict":
        return
    # First thresholds within each round. No spectator probabilities
    # select the friendly alerts. Intervals quantify precision.
    pr = p["friend"]
    for task, lag, cut in [
        ("link", "delay", 0.4),
        ("trade", "wait", 0.2),
        ("lost", "selfdeath", 0.15),
        ("trapped", "selfdeath", 0.1),
        ("survive", "wait", 0.2),
        ("later", "delay", 0.2),
    ]:
        prob = pr[task][a, h]
        elig = np.flatnonzero(u["blind"] & (prob >= cut))
        ix = elig[first(r[a][elig], u["clock"][elig], prob[elig])]
        if not len(ix):
            continue
        hit = v[task][a[ix], h[ix]].astype(bool)
        good = ix[hit]
        lag0 = u[lag][good]
        lead = np.minimum(u["exchange"][good], u["fire"][good])
        assert (lag0 <= 128).all()
        rows.append(
            dict(
                split=s,
                scope="alert",
                task=task,
                model="friend",
                cut=cut,
                n=len(ix),
                base=prob[ix].mean(),
                hits=len(good),
                false=len(ix) - len(good),
                median=np.median(lag0) / 64 if len(good) else np.nan,
                early=(lead > 32).sum(),
                one=(lag0 > 64).sum(),
                **bootstrap(d, r[a[ix]])(hit.astype(float)),
            )
        )
    np.savez(
        OUT / "teakscore-local.npz",
        e=t["e"],
        helper=np.column_stack([pr[k][a, h] for k in TASK]),
        roster=p["roster"]["win"],
        **p["chain"],
    )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "ebonyview-local.npz") as f:
        u = dict(f)
    np.testing.assert_array_equal(t["e"][t["a"]], u["e"])
    np.testing.assert_array_equal(t["sort"][t["a"], t["h"]], u["i"])
    rows = []
    for s in SPLITS:
        audit(t, d, s, rows, u)
        print(s, flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "teakscore.csv", index=False, float_format="%.9f")
    print(m.query("scope=='all' & task=='win' & ref=='roster'").to_string(index=False))


if __name__ == "__main__":
    main()
