"""Predict the first recorded nondeath C4 release over the next three seconds.
All development samples have exactly one live carrier and are preplant.
First drop must belong to this player. A fast transfer additionally needs
a different T to pick up within two seconds before any later drop or plant.
Early transfer keeps the full risk set but scores earlier releases as misses.
Same-tick ambiguity is excluded from the positive fast class only. A release
can have many causes. No game intent or acoustic perception is observed.
Two timing controls are distinct. Lag keeps the pooled latest interactions
and substitutes one-second-old links on current distance weights. Old_links
also substitutes pooled interactions. Wrong reassigns teammate links among
live candidates. Rotated_cues changes the listener on potential step counts.
Receiver Briers sum over classes. Joint adds no fast transfer as class six.
Probability outputs for the nested events are scored as separate binary
forecasts. They should not be interpreted as a joint distribution.
"""

import numpy as np
import pandas as pd
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def anchors(h):
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    r = np.flatnonzero((inv.sum(1) == 1) & (h[:, -1, 0, 13] == 0))
    c = inv[r].argmax(1)
    assert (h[r, -1, c, 5] > 0).all()
    return r, c


def labels(d, r, c):
    z = d.iloc[r]
    lead = np.zeros(len(r), int)
    b = np.full(len(r), -1)
    wait = np.full(len(r), -1)
    death = np.zeros(len(r), bool)
    tied = np.zeros(len(r), bool)
    invalid = np.zeros(len(r), bool)
    for (series, demo), ix in z.groupby(["series", "demo"]).indices.items():
        ev = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        if not len(ev):
            continue
        gap = ev[None, :, 1] - z.seconds.to_numpy(int)[ix, None] * 64
        ok = (ev[None, :, 0] == z["round"].to_numpy()[ix, None]) & (gap > 0) & (gap <= 192)
        loc = np.where(ok.any(1))[0]
        a = ix[loc]
        best = np.where(ok, gap, 999).argmin(1)[loc]
        invalid[a] = ev[best, 2] != c[a]
        lead[a] = gap[loc, best]
        death[a], wait[a], b[a], tied[a] = ev[best, 3:7].T
    drop = (lead > 0) & ~death & ~invalid
    fast = drop & ~tied & (wait > 0) & (wait <= 128) & (b != c) & (b >= 0)
    return dict(drop=drop, fast=fast, lead=lead, receiver=b, wait=wait, death=death, tied=tied, invalid=invalid)


def design(d, h, r, c):
    from pacehear16 import signals
    from peekstop16 import summarize

    a = np.arange(len(r))
    live = h[r, -1, :, 5] > 0
    ally = live.copy()
    ally[a, c] = False
    friend = ally[:, :5]
    peer = peer_index(ally)[:, :5]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, :, :5]
    own = pose[a, :, c]
    np.testing.assert_allclose(own[:, -1, :5], h[r, -1, c, :5])
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, :, c]
    item, ammo, reload = ready[:, -1].T
    held = item == 3
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1, c] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, :, c, 0]
    distance = np.linalg.norm(h[r, -1, :, :3] - h[r, -1, c, :3][:, None], axis=-1)
    near = np.exp(-distance / 500) * ally
    close = np.exp(-distance[:, :5] / 180) * friend
    sec = d.seconds.to_numpy()[r]
    team = np.c_[
        sec,
        sec <= 20,
        sec >= 90,
        live[:, :5].sum(1),
        live[:, 5:].sum(1),
        h[r, -1, c, 5],
        h[r, -1, c, 7],
        zone,
        near[:, :5].sum(1),
        near[:, :5].max(1),
        near[:, 5:].max(1),
        close.max(1),
        close.sum(1),
        inv.sum(1),
    ]
    state = np.c_[
        team,
        item == 1,
        item == 2,
        held,
        item == 4,
        ammo <= 0,
        reload == 1,
        ready[:, -2, 0] != item,
        held & (ready[:, -2, 0] != 3),
        held & ~zone,
        held * close.max(1),
    ]

    def gesture(end):
        own_seq = own[:, end - 4 : end + 1]
        pitch = own_seq[:, -1, 4]
        return np.c_[summarize(own_seq), pitch, np.abs(pitch), pitch - own_seq[:, 0, 4], pitch > 25, pitch < -15]

    def link(end):
        # Distances and motion reference both avatars at the same sampled times.
        # The shifted control rotates bearing features among current live receivers.
        delta = pose[:, end, :, :3] - own[:, end, None, :3]
        prev = pose[:, end - 4, :, :3] - own[:, end - 4, None, :3]
        v = np.linalg.norm(delta, axis=2)
        projected = np.linalg.norm(2 * delta - prev, axis=2)
        theta = np.arctan2(delta[:, :, 1], delta[:, :, 0])
        out = np.cos(theta - np.deg2rad(own[:, end, None, 3]))
        toward = np.cos(theta + np.pi - np.deg2rad(pose[:, end, :, 3]))
        align = np.exp(6 * (out - 1))
        return np.stack(
            [
                align,
                np.exp(5 * (toward - 1)),
                out * toward,
                (np.linalg.norm(prev, axis=2) - v) / 125,
                np.exp(-projected / 200),
            ],
            2,
        )

    def coupled(v):
        return np.c_[(v * close[:, :, None]).sum(1), (v * close[:, :, None]).max(1)]

    latest = link(16)
    old = link(8)
    now = gesture(16)
    lag = gesture(8)
    moves = np.c_[state, now]
    pooled = np.c_[moves, (latest * friend[:, :, None]).max(1)]
    actual = np.c_[pooled, coupled(latest)]
    shot = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:].sum(1) > 0
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, -2:].any(1)
    sound = signals(d, h, r, c)
    cues = np.c_[
        shot[a, c],
        shot[:, :5].sum(1),
        shot[:, 5:].sum(1),
        seen[a, c].sum(1),
        seen[a, :, c].sum(1),
        sound["own"].sum(1),
        sound["ally"].sum(1),
        sound["enemy"].sum(1),
    ]

    path = np.linalg.norm(np.diff(h[r, -3:, :, :3], axis=1), axis=-1).sum(1) * live
    activity = np.c_[
        path[a, c],
        (path[:, :5] * friend).sum(1),
        path[:, 5:].sum(1),
        (path[:, :5] * close).sum(1),
        (path[:, 5:] * near[:, 5:]).sum(1),
    ]
    totals = np.c_[sound["totals"][:, :2].sum(1), sound["totals"][:, 2:].sum(1)]

    def part(x):
        return np.c_[moves, (x * friend[:, :, None]).max(1), coupled(x)]

    forms = dict(
        team=team,
        state=state,
        gesture=moves,
        pooled=pooled,
        actual=actual,
        wrong=np.c_[pooled, coupled(latest[a[:, None], peer])],
        lag=np.c_[pooled, coupled(old)],
        older=np.c_[state, lag],
        cues=np.c_[actual, cues],
        no_shot=np.c_[actual, cues[:, 3:]],
        no_view=np.c_[actual, cues[:, :3], cues[:, 5:]],
        no_steps=np.c_[actual, cues[:, :5]],
        no_own_step=np.c_[actual, cues[:, :5], cues[:, 6:]],
        no_ally_step=np.c_[actual, cues[:, :6], cues[:, 7]],
        no_enemy_step=np.c_[actual, cues[:, :7]],
        no_pitch=np.c_[state, now[:, :8], actual[:, moves.shape[1] :], cues],
        no_angles=np.c_[part(latest[:, :, 3:]), cues],
        no_velocity=np.c_[part(latest[:, :, :3]), cues],
        rotated_cues=np.c_[actual, cues[:, :6], sound["wrong"][:, :2].sum(1), sound["wrong"][:, 2:].sum(1)],
        old_links=np.c_[part(old), cues],
        pace=np.c_[actual, cues[:, :5], activity],
        pace_steps=np.c_[actual, cues, activity],
        all_ranges=np.c_[actual, cues[:, :6], activity, totals],
    )
    assert all(np.isfinite(v).all() for v in forms.values())
    aux = dict(
        held=held,
        zone=zone,
        multi=friend.sum(1) >= 2,
        links=latest,
        old_links=old,
        wrong_links=latest[a[:, None], peer],
        distance=distance[:, :5],
        available=friend,
        nearest=close.argmax(1),
        aimed=(close * latest[:, :, 0]).argmax(1),
        projected=(latest[:, :, 4] * friend).argmax(1),
        pitch=own[:, -1, 4],
        ally_fire=shot[:, :5].sum(1) > shot[a, c],
    )
    return forms, aux


def fit(d, r, n, forms, z, split):
    bank = {name: {k: np.full(len(r), np.nan) for k in forms} for name in ["drop", "fast", "early_transfer"]}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        a, b = np.isin(r, tr), np.isin(r, te)
        if not b.any():
            continue
        assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
        if name:
            assert not d["map"].iloc[r[a]].eq(name).any()
        for k, X in forms.items():
            sc = StandardScaler()
            train = sc.fit_transform(X[a])
            test = sc.transform(X[b])
            for label, pred in bank.items():
                model = LogisticRegression(C=0.012, max_iter=250, tol=0.0002).fit(train, z[label][a])
                assert model.n_iter_.max() < 250 and np.isnan(pred[k][b]).all()
                pred[k][b] = model.predict_proba(test)[:, 1]
    held = (r >= n) == (split == "extra")
    for pred in bank.values():
        for x in pred.values():
            np.testing.assert_array_equal(np.isfinite(x), held)
    return bank, held


def score(d, r, c, z, aux, bank, held, split, rows):
    from sklearn.metrics import average_precision_score

    rd = pd.factorize(pd.MultiIndex.from_frame(d.iloc[r][["series", "demo", "round"]]))[0]
    sec = d.seconds.to_numpy()[r]
    order = np.lexsort((sec, rd))
    assert not z["invalid"].any()
    assert (np.diff(sec[order])[np.diff(rd[order]) == 0] >= 5).all()
    assert aux["available"][np.arange(len(r)), z["receiver"]][z["fast"]].all()
    for label, pred in bank.items():
        y = z[label]

        def emit(k, id, scope, cut=None, ref="state", boot=False, pred=pred, y=y, label=label):
            if not len(id):
                return
            p = pred[k][id]
            truth = y[id]
            lead = z["lead"][id][truth] / 64
            other = z["drop"][id] & ~truth
            err = (truth - p) ** 2
            delta = (truth - pred[ref][id]) ** 2 - err
            rec = dict(
                split=split,
                label=label,
                model=k,
                ref=ref,
                scope=scope,
                cut=cut,
                n=len(id),
                rounds=np.unique(rd[id]).size,
                series=d.series.iloc[r[id]].nunique(),
                hits=truth.sum(),
                false=(~truth).sum(),
                death=z["death"][id].sum(),
                other_release=other.sum(),
                tied=z["tied"][id].sum(),
                rate=truth.mean(),
                forecast=p.mean(),
                brier=err.mean(),
                gain=delta.mean(),
                logloss=-np.log(np.where(truth, p, 1 - p).clip(min=1e-9)).mean(),
                ap=average_precision_score(truth, p) if truth.any() else np.nan,
                c4_equipped=aux["held"][id].sum(),
                zone=aux["zone"][id].sum(),
                one_second=(lead >= 1).sum(),
                timely=(lead >= 1).sum() / len(id),
                median_lead=np.median(lead) if truth.any() else np.nan,
            )
            if boot:
                group = pd.factorize(d.series.iloc[r[id]])[0]
                m = group.max() + 1
                sim = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 4000)
                mean = sim @ np.bincount(group, delta) / (sim @ np.bincount(group))
                rec["low"], rec["high"] = np.quantile(mean, [0.025, 0.975])
            if label != "drop":
                good = id[truth]
                multi = good[aux["multi"][good]]
                rec["multi"] = len(multi)
                rec["model_named"] = (aux["predicted"][good] == z["receiver"][good]).sum()
                rec["projected_named"] = (aux["projected"][good] == z["receiver"][good]).sum()
                rec["pickup_lead"] = np.median((z["lead"][good] + z["wait"][good]) / 64) if len(good) else np.nan
                rec["pickup_over_second"] = ((z["lead"][good] + z["wait"][good]) >= 64).sum()
                rec["chance"] = (1 / aux["available"][multi].sum(1)).sum()
                for attr in ["nearest", "aimed", "projected"]:
                    rec[attr] = (aux[attr][multi] == z["receiver"][multi]).sum()
            rows.append(rec)

        for ref in ("pace", "all_ranges"):
            emit("pace_steps", np.flatnonzero(held), "step_control", ref=ref, boot=True)
        for k in pred:
            if k in ("pace", "pace_steps", "all_ranges"):
                continue
            if k.startswith("no_") or k in ("rotated_cues", "old_links"):
                emit("cues", np.flatnonzero(held), "component", ref=k, boot=True)
                continue
            emit(k, np.flatnonzero(held), "all", boot=True)
        for ref in ["gesture", "pooled", "wrong", "lag"]:
            for name, flag in dict(full=held, multiple=aux["multi"], unequipped=~aux["held"]).items():
                emit("actual", np.flatnonzero(held & flag), name, ref=ref, boot=True)
        emit("gesture", np.flatnonzero(held), "timing", ref="older", boot=True)
        emit("cues", np.flatnonzero(held), "context", ref="actual", boot=True)
        for name, flag in dict(
            equipped=aux["held"],
            in_zone=aux["zone"],
            ready_outside=aux["held"] & ~aux["zone"],
            no_gun=~aux["ally_fire"],
            gun=aux["ally_fire"],
            early=sec <= 20,
            late=sec >= 75,
        ).items():
            emit("actual", np.flatnonzero(held & flag), name)

        def first(mask):
            valid = order[held[order] & mask[order]]
            return valid[np.unique(rd[valid], return_index=True)[1]]

        emit("cues", first(aux["held"] & ~aux["zone"]), "first_outside_draw")
        for cut in [0.02, 0.05, 0.10] if label == "early_transfer" else [0.05, 0.10, 0.20, 0.40]:
            for k in ["team", "state", "gesture", "actual", "wrong", "cues"]:
                id = first(pred[k] >= cut)
                emit(k, id, "first", cut)
            id = first((pred["cues"] >= cut) & ~aux["held"])
            emit("cues", id, "first_no_c4_drawn", cut)
            if split == "extra" and cut == 0.10:
                id = first(pred["actual"] >= cut)
                for event in [True, False]:
                    example = id[(y[id] == event) & (pred["actual"][id] > pred["state"][id])]
                    if not len(example):
                        continue
                    i = example[0]
                    print(
                        label,
                        event,
                        d["map"].iloc[r[i]],
                        sec[i],
                        c[i],
                        {k: aux[k][i].item() for k in ("held", "pitch", "nearest", "aimed", "predicted")},
                        {k: z[k][i].item() for k in ("lead", "receiver", "wait")},
                        pred["actual"][i],
                        pred["state"][i],
                    )


def receivers(d, r, n, z, aux, split, held, rows, risk):
    """Choice among all live teammates. Fit only on fast transfer labels in training.
    Raw nearest and predicted candidate scores evaluated conditional on a fast transfer.
    The first-call audit uses these choices without conditioning which alerts to emit.
    """
    from scipy.optimize import minimize
    from scipy.special import softmax

    available = aux["available"]
    dist = aux["distance"]
    base = np.stack([np.log1p(dist), np.exp(-dist / 250)], axis=-1)
    features = {
        "distance": base,
        "angles": np.concatenate([base, aux["links"][:, :, :3]], axis=2),
        "movement": np.concatenate([base, aux["links"][:, :, 3:]], axis=2),
        **{k: np.concatenate([base, aux[k]], axis=2) for k in ["links", "wrong_links", "old_links"]},
    }
    prob = {k: np.zeros_like(dist, dtype=float) for k in features}
    for _, _, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        train = np.flatnonzero(np.isin(r, tr) & z["fast"] & aux["multi"])
        test = np.flatnonzero(np.isin(r, te) & available.any(1))
        if not len(test):
            continue
        mask = available[train]
        target = np.eye(5)[z["receiver"][train]]
        assert (target * mask).sum() == len(train)
        for k, x in features.items():
            sc = StandardScaler().fit(x[train][mask])
            u = (x[train] - sc.mean_) / sc.scale_

            def loss(w, u=u, mask=mask, target=target):
                p = softmax(np.where(mask, u @ w, -np.inf), axis=1)
                cost = -(target * np.log(p.clip(min=1e-25))).sum() + 2 * (w @ w)
                grad = np.einsum("ij,ijk->k", p - target, u) + 4 * w
                return cost, grad

            fit = minimize(loss, np.zeros(u.shape[-1]), jac=True, method="L-BFGS-B")
            assert fit.success
            v = (x[test] - sc.mean_) / sc.scale_
            prob[k][test] = softmax(np.where(available[test], v @ fit.x, -np.inf), axis=1)
    aux["predicted"] = prob["links"].argmax(1)
    # Sixth class is no fast transfer. Keep every held anchor for this score.
    multi = z["fast"] & aux["multi"]
    for scope, flag in dict(multi=multi, one_second=multi & (z["lead"] >= 64), joint=held).items():
        ix = np.flatnonzero(held & flag)
        correct = np.where(z["fast"][ix], z["receiver"][ix], 5)
        targets = np.eye(6 if scope == "joint" else 5)[correct]
        distros = {k: q[ix] for k, q in prob.items()}
        if scope == "joint":
            p = risk[ix, None]
            distros = {k: np.c_[q * p, 1 - p] for k, q in distros.items()}
        g = pd.factorize(d.series.iloc[r[ix]])[0]
        m = g.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 4000)
        for k, q in distros.items():
            np.testing.assert_allclose(q.sum(1), 1.0)
            err = ((q - targets) ** 2).sum(1)
            delta = ((distros["distance"] - targets) ** 2).sum(1) - err
            bs = boot @ np.bincount(g, delta) / (boot @ np.bincount(g))
            top = q.argmax(1) == correct
            rows.append(
                dict(
                    split=split,
                    label="receiver",
                    scope=scope,
                    model=k,
                    ref="distance",
                    n=len(ix),
                    hits=top.sum(),
                    rate=top.mean(),
                    forecast=q.max(1).mean(),
                    nearest=(aux["nearest"][ix] == correct).sum() if scope != "joint" else np.nan,
                    brier=err.mean(),
                    logloss=-np.log(q[np.arange(len(ix)), correct]).mean(),
                    gain=delta.mean(),
                    low=np.quantile(bs, 0.025),
                    high=np.quantile(bs, 0.975),
                )
            )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, c = anchors(h)
    forms, aux = design(d, h, r, c)
    z = labels(d, r, c)
    z["early_transfer"] = z["fast"] & (z["lead"] >= 64)
    rows = []
    for split in ["teams", "maps", "extra"]:
        bank, held = fit(d, r, n, forms, z, split)
        for task in ["fast", "early_transfer"]:
            for p in bank[task].values():
                p[held & ~aux["available"].any(1)] = 0.0
        receivers(d, r, n, z, aux, split, held, rows, bank["fast"]["cues"])
        score(d, r, c, z, aux, bank, held, split, rows)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tossrisk.csv", index=False)
    print(
        out.query("scope=='all' and model in ['state','actual','team','cues']")[
            ["split", "label", "model", "hits", "rate", "brier", "gain", "low", "high", "ap"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
