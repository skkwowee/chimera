"""Plant-time CT retake forecasts in development series.

Targets are a first observed defusing flag at any time, and CT round win.
Fit the outcome model on realized five-second branch labels in training
only. Evaluate every branch at test time, weighted by held forecasts.
A defender may close before dying. Movement is a 250-unit reduction in
straight distance while alive, not a declaration of intent. Endings within
five seconds remain in the data. Every prediction is made at plant.

move integrates individual Bernoulli probabilities. paired conditions on
each CT's possible death status. sync models simultaneous approaches
directly. anytwo uses the probability at least two approach at any time
as a proxy for simultaneous movement. tight conditions synchronized
crossings on predicted counts. count_calibrated fits timing using
only the number of approachers. Tighter crossings must be within one second
and both defenders must still meet the distance criterion at the later tick.

raw_project uses the mean, minimum and maximum geometric distance by side
after extrapolating one second of displacement for two seconds. direct_project
skips casualty integration. learned estimates distances at five seconds using
the last living pose for earlier deaths and endings. No collision correction.
These comparisons include exploratory choices on development data.
"""

import numpy as np
import pandas as pd
from fusepush16 import assemble, events, features, fit
from fuserisk16 import counts, sets
from fusevalue16 import frame
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def marginal(p):
    """Independent per-defender Bernoulli probabilities to a count law."""
    m = np.zeros((len(p), 6))
    m[:, 0] = 1
    for q in p.T:
        m = m * (1 - q[:, None]) + np.roll(m, 1, 1) * q[:, None]
    np.testing.assert_allclose(m.sum(1), 1)
    return m


def paired(risk, stay, die):
    """Joint law of CT deaths and approaches, allowing within-CT dependence."""
    mass = np.zeros((len(risk), 6, 6))
    mass[:, 0, 0] = 1
    for death, p, q in zip(risk[:, 5:].T, stay.T, die.T):
        died = np.roll(mass, 1, 1) * death[:, None, None]
        alive = mass * (1 - death[:, None, None])
        move = alive * p[:, None, None] + died * q[:, None, None]
        mass = died + alive - move + np.roll(move, 1, 2)
    np.testing.assert_allclose(mass.sum(2), marginal(risk[:, 5:]), atol=1e-10)
    return (marginal(risk[:, :5])[:, :, None, None] * mass[:, None]).reshape(len(risk), 36, 6)


def conditional(x, y, idx, j, can, lost, groups):
    """Fit on training death status, evaluate both states for every held player."""
    board = np.zeros((*can.shape, 2))
    for a, b in groups:
        train = a[idx] & can[idx, j]
        test = b[idx]
        u = x[train]
        v = x[test]
        sc = StandardScaler().fit(u)
        model = LogisticRegression(C=0.03, max_iter=300).fit(
            np.c_[sc.transform(u), lost[idx[train], j[train]]], y[train]
        )
        for t in range(2):
            prob = model.predict_proba(np.c_[sc.transform(v), np.full(len(v), t)])[:, 1]
            board[idx[test], j[test], t] = prob * can[idx[test], j[test]]
    return board


def value(x, y, change, branch, actual, groups, kind):
    """Return scores of all 36 casualty states crossed with each approach count."""
    levels = dict(none=1, count=6, duo=2, tight=12)[kind]
    score = np.full((len(x), 36, levels), np.nan)
    # Same controls as fusevalue. The witnessed count carries no player identity.
    for a, b in groups:
        rows = np.flatnonzero(a)
        sc = StandardScaler().fit(x[a])
        fixed = sc.transform(x)
        train = change[rows, branch[a]]
        ft = StandardScaler().fit(train)
        fit_x = np.c_[fixed[a], ft.transform(train)]
        candidate = np.arange(levels)[:, None]
        if kind != "none":
            tr = actual[a].reshape(a.sum(), -1)
            if kind == "tight":
                candidate = np.indices((6, 2)).reshape(2, 12).T
            f = StandardScaler().fit(tr)
            fit_x = np.c_[fit_x, f.transform(tr)]
            candidate = f.transform(candidate)
        model = LogisticRegression(C=0.04, max_iter=300).fit(fit_x, y[a])
        assert model.n_iter_[0] < 300
        linear = model.intercept_ + (fixed[b] @ model.coef_[0, : x.shape[1]])[:, None]
        delta = (
            ft.transform(change[b].reshape(-1, train.shape[1]))
            @ model.coef_[0, x.shape[1] : x.shape[1] + train.shape[1]]
        )
        baseline = linear + delta.reshape(-1, 36)
        offsets = candidate @ model.coef_[0, -candidate.shape[1] :] if kind != "none" else np.zeros(1)
        score[b] = expit(baseline[:, :, None] + offsets)
    return score


def probabilities(d, r, n, split, kitdata, lost, groups, mask, risk):
    bomb, x, kit, count, clock, hit, duo, tight = kitdata
    idx, j, forms, sync, can, _ = features(bomb, x, kit, count, clock)
    select = {k: forms[k] for k in ("state", "squad_motion", "move", "wrong_motion", "threat")}
    _, pred = fit(d, r, n, split, idx, select, hit[idx, j], can[idx, j])
    mass = counts(risk)
    mixes = {}
    for k, p in pred.items():
        board = np.zeros_like(can, dtype=float)
        board[idx, j] = p
        mixes[k] = mass[:, :, None] * marginal(board[mask])[:, None, :]
    q = conditional(forms["move"], hit[idx, j], idx, j, can, lost[:, 5:], groups)[mask]
    mixes["paired"] = paired(risk, q[:, :, 0], q[:, :, 1])
    for m in mixes.values():
        np.testing.assert_allclose(m.sum(2), mass, atol=1e-8)
    _, p = fit(d, r, n, split, np.arange(len(r)), {"move": sync["move"]}, duo, can.sum(1) >= 2)
    pair = p["move"][mask]
    two = mixes["move"][:, :, 2:].sum((1, 2))
    joint = synchrony(sync["move"], hit.sum(1), tight, groups)
    frequency = synchrony(sync["move"][:, :0], hit.sum(1), tight, groups)
    return mixes, dict(sync=pair, anytwo=two), sync["move"], joint[mask], frequency[mask]


def synchrony(x, num, tight, groups):
    """Conditional probability of close crossings, given an approach count."""
    q = np.zeros((len(num), 6))
    for a, b in groups:
        train = a & (num >= 2)
        assert np.unique(tight[train]).size == 2
        data = np.c_[x, num]
        sc = StandardScaler().fit(data[train])
        model = LogisticRegression(C=0.015, max_iter=300).fit(sc.transform(data[train]), tight[train])
        for k in range(2, 6):
            q[b, k] = model.predict_proba(sc.transform(np.c_[x[b], np.full(b.sum(), k)]))[:, 1]
    return q


def endpoint(d, r, t, live):
    """Supervised target only. Stop each trajectory at death or round end."""
    from fuseclock16 import rounds

    target = np.zeros(live.shape)
    seen = np.zeros(len(r), bool)
    for row, tick, bomb, x, _ in rounds(d):
        i = np.searchsorted(r, row)
        assert row == r[i] and tick == t[i] and not seen[i]
        seen[i] = True
        z = x[:321]
        alive = z[:, :, 0] > 0
        np.testing.assert_array_equal(alive[0], live[i])
        stop = len(z) - 1 - alive[::-1].argmax(0)
        target[i] = np.linalg.norm(z[stop, np.arange(10), 2:5] - bomb, axis=1)
    assert seen.all()
    return target


def positions(r, x, live, bomb, groups, target):
    """Forecast terminal distance using both teams' movement. No wall correction for straight projection."""
    from fuserisk16 import inputs
    from sklearn.linear_model import Ridge
    from social16 import peer_index

    check, _, _, player, _ = inputs()
    np.testing.assert_array_equal(check, r)
    peer = peer_index(live)
    rows = np.arange(len(r))[:, None]
    here = x[:, -1, :, :3] - bomb[:, None]
    velocity = x[:, -1, :, :3] - x[:, 0, :, :3]
    length = lambda v: np.linalg.norm(v, axis=2)
    now = length(here)

    def summarize(v):
        v = v.reshape(-1, 2, 5)
        valid = live.reshape(-1, 2, 5)
        return np.c_[
            (v * valid).sum(2) / valid.sum(2), np.where(valid, v, np.inf).min(2), np.where(valid, v, -np.inf).max(2)
        ]

    forms = {
        "still": now,
        "project": length(here + 2 * velocity),
        "reverse": length(here - 2 * velocity),
        "ct_only": length(here + 2 * velocity * (np.arange(10) >= 5)[None, :, None]),
        "t_only": length(here + 2 * velocity * (np.arange(10) < 5)[None, :, None]),
        "one_second": length(here + velocity),
        "wrong_project": length(here + 2 * velocity[rows, peer]),
    }
    state = np.concatenate([player["place"], now[..., None]], axis=2)
    movement = np.stack(
        [length(velocity), now - length(here + velocity), length(x[:, 0, :, :3] - bomb[:, None]) - now], axis=2
    )
    for key, col in dict(learned=movement, swapped=movement[rows, peer], static=None).items():
        z = state if col is None else np.concatenate([state, col], axis=2)
        pred = np.full(live.shape, np.nan)
        for a, b in groups:
            train = live & a[:, None]
            sc = StandardScaler().fit(z[train])
            fit = Ridge(alpha=100).fit(sc.transform(z[train]), (target - now)[train])
            step = fit.predict(sc.transform(z[b].reshape(-1, z.shape[2]))).reshape(-1, 10)
            pred[b] = (now[b] + step).clip(min=0)
        forms[key] = pred
    return summarize(target), {k: summarize(v) for k, v in forms.items()}


def scenario(x, real, possible, y, change, branch, groups, mass):
    """Train with endpoint labels and score held rounds only through pre-plant projections."""
    ans = {k: np.full(len(x), np.nan) for k in possible}
    for a, b in groups:
        train = np.c_[x[a], real[a], change[np.flatnonzero(a), branch[a]]]
        sc = StandardScaler().fit(train)
        model = LogisticRegression(C=0.04, max_iter=300).fit(sc.transform(train), y[a])
        coef = model.coef_[0] / sc.scale_
        shift = model.intercept_[0] - sc.mean_ @ coef
        base = shift + (x[b] @ coef[: x.shape[1]])[:, None] + change[b] @ coef[-change.shape[-1] :]
        for k, v in possible.items():
            p = expit(base + (v[b] @ coef[x.shape[1] : x.shape[1] + v.shape[1]])[:, None])
            ans[k][b] = (p * mass[b]).sum(1)
    return ans


def study():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, live, base, first, wait, change = frame()
    index, bomb, x, kit, count, clock, hit, duo, _, _, _, tight, _ = assemble(d, events(d))
    np.testing.assert_array_equal(index, r)
    np.testing.assert_array_equal(live, x[:, -1, :, 5] > 0)
    assert not (hit & ~live[:, 5:]).any()
    lost = (first > 0) & (first <= 320)
    death = lost.reshape(-1, 2, 5).sum(2)
    branch = death[:, 0] * 6 + death[:, 1]
    target = endpoint(d, r, t, live)
    rows = []
    for split in ("teams", "maps", "extra"):
        mask = (r >= n) == (split == "extra")
        groups = list(sets(d, n, r, split))
        np.testing.assert_array_equal(np.sum([b for _, b in groups], axis=0), mask)
        with np.load(OUT / f"fuserisk-{split}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], r[mask])
            risk = z["full_5"]
        mass = counts(risk)
        mixes, sync, pooled, joint, frequency = probabilities(
            d, r, n, split, (bomb, x, kit, count, clock, hit, duo, tight), lost, groups, mask, risk
        )
        # Score intermediate event forecasts directly, independently of the transfer.
        output = dict(r=r[mask], tick=t[mask])
        intermediate(
            d,
            r[mask],
            split,
            mixes,
            sync,
            joint,
            frequency,
            branch[mask],
            hit[mask].sum(1),
            duo[mask],
            tight[mask],
            rows,
        )
        real, possible = positions(r, x, live, bomb, groups, target)
        law = np.zeros((len(r), 36))
        law[mask] = mass
        for task, y in dict(start=wait >= 0, win=1 - d.win.to_numpy()[r]).items():
            with np.load(OUT / f"fusevalue-{split}-local.npz") as z:
                np.testing.assert_array_equal(z["r"], r[mask])
                mixed = (z[task + "_lean_full_5"] + z[task + "_direct_full_5"]) / 2
                direct = (z[task + "_lean"] + z[task + "_direct"]) / 2
                full = z[task + "_direct_full_5"]
            pred = dict(mixed=mixed, direct=direct, full=full)
            pair = {}
            for key in ("lean", "direct"):
                common = base[key]
                expanded = np.c_[common, pooled]
                raw = np.full(len(r), np.nan)
                for a, b in groups:
                    raw[b] = binary(expanded, y, a, b)
                plain = value(common, y, change, branch, None, groups, "none")[mask]
                direct_project = np.full(len(r), np.nan)
                for a, b in groups:
                    direct_project[b] = binary(np.c_[common, possible["project"]], y, a, b)
                crossing = value(common, y, change, branch, np.c_[hit.sum(1), tight], groups, "tight")[mask].reshape(
                    -1, 36, 6, 2
                )
                tight_value = crossing[:, :, :, 0] * (1 - joint[:, None, :]) + crossing[:, :, :, 1] * joint[:, None, :]
                control = value(expanded, y, change, branch, None, groups, "none")[mask]
                push = value(common, y, change, branch, hit.sum(1), groups, "count")[mask]
                simultaneous = value(common, y, change, branch, duo, groups, "duo")[mask]
                portion = dict(
                    replay=(mass * plain[:, :, 0]).sum(1),
                    direct_move=raw[mask],
                    direct_project=direct_project[mask],
                    tight=(mixes["move"] * tight_value).sum((1, 2)),
                    count_calibrated=(
                        mixes["move"]
                        * (
                            crossing[:, :, :, 0] * (1 - frequency[:, None, :])
                            + crossing[:, :, :, 1] * frequency[:, None, :]
                        )
                    ).sum((1, 2)),
                    mixed_move=(mass * control[:, :, 0]).sum(1),
                )
                for k, v in scenario(common, real, possible, y, change, branch, groups, law).items():
                    portion[k] = v[mask]
                for k in ("still", "project", "reverse", "wrong_project", "ct_only", "t_only", "one_second"):
                    direct_loc = value(np.c_[common, possible[k]], y, change, branch, None, groups, "none")[mask]
                    portion["raw_" + k] = (mass * direct_loc[:, :, 0]).sum(1)
                for k, m in mixes.items():
                    portion[k] = (m * push).sum((1, 2))
                for k, q in sync.items():
                    portion[k] = (
                        mass * ((1 - q[:, None]) * simultaneous[:, :, 0] + q[:, None] * simultaneous[:, :, 1])
                    ).sum(1)
                for k, v in portion.items():
                    pair[k] = pair.get(k, 0) + v / 2
            np.testing.assert_allclose(pair.pop("replay"), mixed, atol=1e-7)
            pred.update(pair)

            output.update({task + "_" + k: v for k, v in pred.items()})
            report(d, r[mask], live[mask], task, split, y[mask], pred, rows)
        np.savez_compressed(OUT / f"fusejoin-{split}-local.npz", **output)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusejoin.csv", index=False, float_format="%.9g")
    print(
        out.query("scope=='all' and ref=='mixed' and model in ['learned','static','project','raw_project']")
        .round(6)
        .to_string(index=False)
    )


def intermediate(d, r, split, mixes, sync, joint, frequency, branch, actual, duo, tight, rows):
    diff = setup(d, r)

    def score(task, key, ref, q, p, target):
        def losses(v):
            return np.square(v - target).sum(1)

        err = losses(q)
        rows.append(
            dict(
                split=split,
                task=task,
                scope="all",
                model=key,
                ref=ref,
                n=len(r),
                brier=err.mean(),
                **diff(losses(p) - err),
            )
        )

    count = np.eye(6)[actual]
    truth = np.eye(216)[branch * 6 + actual]
    move = mixes["move"].sum(1)
    for ref in ("state", "squad_motion", "wrong_motion"):
        score("counts", "move", ref, move, mixes[ref].sum(1), count)
    score(
        "joint_counts", "paired", "move", mixes["paired"].reshape(len(r), -1), mixes["move"].reshape(len(r), -1), truth
    )
    score("overlap", "sync", "anytwo", sync["sync"][:, None], sync["anytwo"][:, None], duo[:, None])
    score(
        "close_crossing",
        "tight",
        "anytwo",
        (move * joint).sum(1, keepdims=True),
        sync["anytwo"][:, None],
        tight[:, None],
    )

    score(
        "close_crossing",
        "tight",
        "count_calibrated",
        (move * joint).sum(1, keepdims=True),
        (move * frequency).sum(1, keepdims=True),
        tight[:, None],
    )


def report(d, r, live, task, split, y, pred, rows):
    count = live.reshape(-1, 2, 5).sum(2)
    assert all(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all() for v in pred.values())
    losses = {k: (v - y) ** 2 for k, v in pred.items()}
    for scope, use in dict(all=r >= 0, equal=count[:, 0] == count[:, 1], multiple=count[:, 1] >= 2).items():
        diff = setup(d, r[use])
        for k, p in pred.items():
            refs = ["mixed"]
            if k == "move":
                refs += ["state", "wrong_motion", "squad_motion", "direct_move", "mixed_move", "full"]
            if k == "learned":
                refs += ["static", "swapped", "raw_project", "project"]
            if k == "project":
                refs += ["still", "reverse", "wrong_project"]
            if k == "raw_project":
                refs += [
                    "raw_still",
                    "raw_reverse",
                    "raw_wrong_project",
                    "raw_ct_only",
                    "raw_t_only",
                    "raw_one_second",
                    "direct_project",
                ]
            if k == "tight":
                refs += ["count_calibrated"]
            if k == "sync":
                refs += ["anytwo", "move"]
            if k in ["paired", "threat", "tight"]:
                refs += ["move"]
            if scope != "all" and k not in ("move", "learned", "raw_project"):
                continue
            for ref in refs if scope == "all" else ["mixed"]:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        scope=scope,
                        model=k,
                        ref=ref,
                        n=use.sum(),
                        rate=y[use].mean(),
                        forecast=p[use].mean(),
                        brier=losses[k][use].mean(),
                        logloss=-np.log(np.where(y[use], p[use], 1 - p[use])).mean(),
                        **diff((losses[ref] - losses[k])[use]),
                    )
                )


if __name__ == "__main__":
    study()
