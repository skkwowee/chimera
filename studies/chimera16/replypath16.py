"""Five-second trade or repeat conditional on a hypothetical first firearm kill.

At each development preplant cutoff, remove the hypothetical victim and
evaluate each surviving opposing player's ability to challenge the killer.
Projection is for one second from the cutoff, never from the unseen kill
time. Hold aim, stance and smoke fixed as in triggerpath16. Ray geometry
is an observer approximation. No future action or knowledge is assumed.

Condition scoring on the first opposing gun kill and its identity.
Model whether the next gun death, by cutoff + 5 s, involves this shooter.
If so, model whether that shooter falls (trade) or kills again (repeat).
Other fights, no second kill and early ends count as neither. Follow
volleygrid16 for fractional first orders and audit by dropping all ties.
The "clocks" scope also mixes all fifty conditional distributions using
the held triggerjoint timed probabilities, including no first death.
This scope and its rate bins use no observed future kill as an input.
First-call policies use at most one qualifying clock per round. Equal
budgets rank held scores retrospectively across all windows. The lead
counts require success and at least 64 ticks before the indicated kill.
Other scopes are conditional research diagnostics. The prior includes
the candidate's own projection and both earlier cascadegrid blocks.
Spacing adds the two closest ranges, cone adds proximity-weighted
alignment between the hypothetical victim and any teammate as seen
from the shooter's position. Static adds remaining non-projected cues.
Back reverses all survivor motion. Wrong substitutes a living teammate
for the shooter in the new features, retaining victim and first duel.
Positive gains mean lower Brier. Paired cluster intervals resample the
held predictions; the development folds share training examples.
"""

import numpy as np
import pandas as pd
from cascadegrid16 import BACK
from commitstrict16 import compare
from firstrike16 import I, J
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from volleyfirst16 import folds
from volleygrid16 import read, sequences

CACHE = OUT / "replypath-local.npz"
PAIR = np.where(I < 5, 5 * I + J % 5, 5 * J + I % 5)
SIGN = np.where(I < 5, 1, -1).astype("f")
# A fixed shooter and one of the four non-victim opponents.
H = 5 * (J[:, None] // 5) + (J[:, None] + np.arange(1, 5)) % 5
OUTGOING = 5 * I[:, None] + H % 5
INCOMING = 5 * H + I[:, None] % 5
# A helper's potential supporting threats from the other four allied guns.
TEAM = 5 * (I[:, None] // 5) + (I[:, None] + np.arange(1, 5)) % 5
COVER = 5 * TEAM + J[:, None] % 5
STATIC = [
    "victim_near",
    "killer_near",
    "same_line",
    "sight_in",
    "sight_out",
    "aim_in",
    "aim_out",
    "previous",
    "gunfire",
    "steps",
]
FUTURE = [
    "entry",
    "dwell",
    "escape",
    "new",
    "preaim_in",
    "preaim_out",
    "held_in",
    "held_out",
    "tandem",
    "second_angle",
    "uncovered",
    "closure",
]
NAMES = STATIC + FUTURE


def block(pos, state, cue, valid, path, direction, frozen):
    valid_h = valid[:, OUTGOING]

    def best(x):
        return (x * valid_h).max(2)

    def inbound(x):
        return x[:, INCOMING]

    def outbound(x):
        return x[:, OUTGOING]

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1)

    near_h = np.exp(-np.linalg.norm(pos[:, H] - pos[:, J, None], axis=-1) / 500)
    ray = unit(pos[:, J] - pos[:, I])
    same = np.exp((ray[:, :, None] * ray[:, OUTGOING]).sum(-1).clip(max=1) * 25 - 25)
    near = state[..., 0]
    aimed = state[..., 2] * (0.25 + 0.75 * state[..., 16])
    sight = state[..., 9]
    risk = aimed * (0.25 + 0.75 * sight)
    p = path[:, PAIR]
    start = p[..., 2]
    dwell = p[..., 3]

    # Combine symmetric broad max alignment and the directional
    # ready-aim contrast. The decays differ, so these are indices.
    def allocation(sym, delta):
        return (sym + np.minimum(0, delta[:, PAIR] * SIGN)).clip(min=0) * (0.25 + 0.75 * state[..., 16])

    moving = allocation(p[..., 4], direction)
    held = allocation(p[..., 8], frozen)
    threat = valid * (0.5 * moving + 0.25 * start * near + 0.25 * aimed * dwell)
    risks = inbound(threat)
    other = threat[:, COVER].max(2)
    values = [
        best(near_h),
        best(inbound(near)),
        best(same * inbound(near)),
        best(inbound(sight)),
        best(outbound(sight)),
        best(inbound(risk)),
        best(outbound(risk)),
        best(inbound(cue[..., 4])),
        best(inbound(cue[..., 0])),
        best(inbound(cue[..., 8])),
        best(inbound(start)),
        best(inbound(dwell)),
        best(inbound(sight * (1 - dwell))),
        best(inbound(start * (state[..., 13] == 0))),
        best(inbound(moving)),
        best(outbound(moving)),
        best(inbound(held)),
        best(outbound(held)),
        best(near_h * risks),
        best(same * outbound(threat)),
        best(risks * (1 - outbound(other))),
        best(inbound(p[..., 1])),
    ]
    return np.stack(values, axis=2).astype("f") * valid[..., None]


def generate(h):
    with np.load(OUT / "edgeboard-local.npz") as z:
        r, valid, state, cue = [z[key] for key in ("r", "valid", "state", "cue")]
    with np.load(OUT / "reticlepath-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        bank = z["bank"][..., [18, 26, 34]]
        retreat = z["retreat"][..., 3]
    with np.load(OUT / "triggerpath-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        f, b = z["x"], z["back"]
    pos = h[r, -1, :, :3]
    live = h[r, -1, :, 5] > 0
    np.testing.assert_array_equal(valid, live[:, I] & live[:, J])
    x = np.empty((len(r), 50, len(NAMES)), dtype="f")
    back = np.empty_like(x)
    for i in range(0, len(r), 1250):
        idx = slice(i, i + 1250)
        args = pos[idx], state[idx], cue[idx], valid[idx]
        x[idx] = block(*args, f[idx], bank[idx, :, 0], bank[idx, :, 1])
        back[idx] = block(*args, b[idx], bank[idx, :, 2], retreat[idx])
    peer = rotate(live)
    wrong = x[np.arange(len(r))[:, None], 5 * peer[:, I] + J % 5] * valid[..., None]
    assert np.isfinite(x).all() and np.isfinite(back).all()
    np.testing.assert_array_equal(x[:, :, : len(STATIC)], back[:, :, : len(STATIC)])
    # Rotation permutes candidates over living players on the same side.
    np.testing.assert_allclose(x.sum(1, dtype=float), wrong.sum(1, dtype=float), rtol=1e-6, atol=1e-9)
    # Confirm deterministic reconstruction without overwriting a cache
    # that other local analyses can be reading concurrently.
    entries = dict(r=r, x=x, wrong=wrong, back=back, names=NAMES)
    if CACHE.exists():
        with np.load(CACHE) as prev:
            for key, arr in entries.items():
                np.testing.assert_array_equal(arr, prev[key])
    else:
        np.savez(CACHE, **entries)
    print(CACHE, x.shape, x.dtype, flush=True)
    return entries


def forms(cache, idx, k):
    r = cache["r"]
    with np.load(OUT / "cascadegrid-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        base = z["base"]
        pool = z["pool"]
        duel = z["duel"]
        possible = z["possible"][:, BACK]
    with np.load(OUT / "coststate-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        pair = z["pair"]
        possible &= z["valid"]
    # The first-kill pair always has its own projection. All additional
    # features here represent survivor opportunities after removing J.
    with np.load(OUT / "triggerpath-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        path = z["x"][:, PAIR]
    parts = [base, pair, path, pool, pool[:, BACK], duel, duel[:, BACK]]
    team_width = sum(a.shape[-1] for a in parts[:5])
    all_prior = np.concatenate(parts, axis=2)
    prior = all_prior[idx, k]
    team = prior[:, :team_width]
    x, back, wrong = [cache[q][idx, k] for q in ("x", "back", "wrong")]
    assert not x[~possible[idx, k]].any()
    cols = dict(
        team=team,
        prior=prior,
        spacing=np.c_[prior, x[:, :2]],
        cone=np.c_[prior, x[:, :3]],
        static=np.c_[prior, x[:, : len(STATIC)]],
        back=np.c_[prior, back],
        wrong=np.c_[prior, wrong],
        full=np.c_[prior, x],
    )
    cache.update(base=all_prior, possible=possible)
    return {key: val.astype(float) for key, val in cols.items()}, x


def predict(d, n, cache, idx, k, split, models, y, w):
    r = cache["r"]
    use, groups = folds(d, r, n, split)
    possible = cache["possible"][idx, k]
    linked = y[:, :2].any(1)
    assert not linked[~possible].any()
    estimates = {name: np.zeros((len(idx), 2)) for name in models}
    marginal = {}
    if split == "strict":
        with np.load(OUT / "triggerjoint-strict-local.npz") as z:
            np.testing.assert_array_equal(z["r"], r)
            mass = z["timed"][:, :50] * cache["possible"]
        marginal = {q: np.zeros((len(r), 3)) for q in models if q != "team"}
    seen = np.zeros(len(r), bool)
    for tr, te in groups:
        assert not seen[te].any()
        seen[te] = True
        a = tr[idx] & possible
        b = te[idx] & possible
        if marginal:
            loc = np.flatnonzero(te)
            ii, jj = np.nonzero(mass[te])
            box = (loc[ii], jj)
            base = cache["base"][box].astype(float)
            dim = base.shape[1]
        for key, x in models.items():
            fitted = []
            for col, (fit, target) in enumerate([(a, linked), (a & linked, y[:, 0])]):
                m = LogisticRegression(C=0.12, solver="newton-cholesky", tol=2e-6, max_iter=60)
                m.fit(x[fit], target[fit], sample_weight=w[fit])
                assert m.n_iter_.max() < 60
                if b.any():
                    estimates[key][b, col] = m.predict_proba(x[b])[:, 1]
                fitted.append(m)
            if key in marginal:
                coeff = np.column_stack([m.coef_[0] for m in fitted])
                logits = base @ coeff[:dim] + np.array([m.intercept_[0] for m in fitted])
                if len(coeff) > dim:
                    feature = key if key in ("back", "wrong") else "x"
                    added = cache[feature][box][:, : len(coeff) - dim]
                    logits += added @ coeff[dim:]
                same, trade = expit(logits).T
                risk = mass[box] * same
                both = np.bincount(ii, risk, minlength=len(loc))
                lost = np.bincount(ii, risk * trade, minlength=len(loc))
                marginal[key][loc] = np.c_[lost, both - lost, 1 - both]
    np.testing.assert_array_equal(seen, use)
    pred = {}
    for key, probs in estimates.items():
        same, p = probs.T
        pred[key] = np.c_[same * p, same * (1 - p), 1 - same]
    for p in marginal.values():
        np.testing.assert_allclose(p.sum(1), 1)
        assert p.min() >= -1e-10
    return use[idx], pred, marginal


def scores(y, p):
    loss = (p - y) ** 2
    return np.c_[loss.sum(1), loss[:, 0], loss[:, 1], loss[:, 2]]


def evaluate(rows, frame, split, scope, keep, pred, y, w, keys):
    wt = w[keep] / w[keep].sum()
    obs = y[keep]
    p = pred["full"][keep]
    loss = scores(obs, p)
    for key in keys:
        q = pred[key][keep]
        ref = scores(obs, q)
        for j, task in enumerate(["joint", "trade", "repeat", "either"]):
            fields = {}
            if j:
                rate, avg, old = [wt @ v[:, j - 1] for v in (obs, p, q)]
                if task == "either":
                    rate, avg, old = 1 - rate, 1 - avg, 1 - old
                fields = dict(observed=rate, expected=avg, old_expected=old)
            delta = ref[:, j] - loss[:, j]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    ref=key,
                    counts=w[keep].sum(),
                    baseline=wt @ ref[:, j],
                    brier=wt @ loss[:, j],
                    gain=wt @ delta,
                    **fields,
                    **compare(frame.iloc[np.flatnonzero(keep)], delta, wt),
                )
            )


def alarms(rows, d, t, marginal):
    """Can a commentator anticipate the first shooter's further involvement?"""
    r = t["r"]
    frame = d.iloc[r].reset_index(drop=True)
    rounds = ["series", "demo", "round"]
    frame["ix"] = np.arange(len(r))
    k, l = t["k"], t["l"]
    reply = (l >= 0) & (I[k] == J[l])
    repeat = (l >= 0) & (I[k] == I[l])
    assert not (reply & t["alt"]).any()
    linked = reply | repeat
    assert not (frame.groupby(rounds)["seconds"].diff() < 5).any()
    for threshold in [0.25, 0.5]:
        budget = (1 - marginal["full"][:, 2] >= threshold).sum()
        for key, v in marginal.items():
            p = 1 - v[:, 2]
            fixed = np.flatnonzero(p >= threshold)
            first = frame.iloc[fixed].drop_duplicates(rounds)["ix"].to_numpy()
            equal = np.argsort(-p, kind="stable")[:budget]
            for method, q in dict(fixed=fixed, first=first, equal=equal).items():
                rows.append(
                    dict(
                        split="strict",
                        scope=method + "_" + str(round(threshold * 100)),
                        task="alarm",
                        ref=key,
                        counts=len(q),
                        expected=p[q].mean(),
                        observed=linked[q].mean(),
                        trades=reply[q].sum(),
                        repeats=repeat[q].sum(),
                        misses=(~linked[q]).sum(),
                        lead_first=((t["lead"][q] >= 64) & linked[q]).sum(),
                        lead_second=((t["time"][q] >= 64) & linked[q]).sum(),
                        no_first=(k[q] < 0).sum(),
                        only_one=((k[q] >= 0) & (l[q] < 0)).sum(),
                        different=((l[q] >= 0) & ~linked[q]).sum(),
                    )
                )
            if threshold == 0.5 and key == "full":
                for outcome, mask in dict(trade=reply, repeat=repeat, miss=~linked).items():
                    q = first[mask[first] & (t["lead"][first] >= 64)]
                    if not len(q):
                        continue
                    i = q[p[q].argmax()]
                    print(
                        outcome,
                        int(r[i]),
                        frame.iloc[i][["demo", "round", "seconds"]].tolist(),
                        v[i].round(4),
                        int(k[i]),
                        int(l[i]),
                        int(t["lead"][i]),
                        int(t["time"][i]),
                    )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    cache = generate(h)
    t = read()
    np.testing.assert_array_equal(cache["r"], t["r"])
    idx, w, k, l = sequences(t)
    first = k >= 0
    trade = (l >= 0) & (I[k] == J[l])
    repeat = (l >= 0) & (I[k] == I[l])
    obs = np.c_[trade, repeat, ~(trade | repeat)]
    all_idx, all_w = idx, w
    idx, w, k, l = idx[first], w[first], k[first], l[first]
    r = t["r"][idx]
    y = obs[first]
    models, x = forms(cache, idx, k)
    possible = cache["possible"][idx, k]
    del h
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        use, pred, marginal = predict(d, n, cache, idx, k, split, models, y, w)
        frame = d.iloc[r]
        evaluate(rows, frame, split, "all", use, pred, y, w, [s for s in models if s != "full"])
        if split == "strict":
            reverse_entry = cache["back"][idx, k, 10] > 0
            hidden = x[:, 3:5].max(1) == 0
            scopes = dict(
                untied=~(t["alt"][idx] | t["last"][idx]),
                no_sight=possible & (x[:, 3:5].max(1) == 0),
                entry_only=(x[:, 3:5].max(1) == 0) & (x[:, 10] > 0),
                forward_only=hidden & (x[:, 10] > 0) & ~reverse_entry,
                reversed_only=hidden & (x[:, 10] == 0) & reverse_entry,
                close=x[:, 0] >= np.exp(-1),
                escape=x[:, 12] >= 0.5,
                line=x[:, 3:5].max(1) > 0,
            )
            for key, mask in scopes.items():
                evaluate(rows, frame, split, key, use & mask, pred, y, w, ["static"])
            clock = {k0: v[all_idx] for k0, v in marginal.items()}
            full = d.iloc[t["r"][all_idx]]
            evaluate(rows, full, split, "clocks", all_idx >= 0, clock, obs, all_w, [q for q in marginal if q != "full"])
            p = 1 - clock["full"][:, 2]
            for name, mask in dict(clocks_25=p >= 0.25, clocks_50=p >= 0.50).items():
                evaluate(rows, full, split, name, mask, clock, obs, all_w, ["static"])
            alarms(rows, d, t, marginal)
        print(split, w[use].sum(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "replypath.csv", index=False, float_format="%.10g")
    print(df.query("split=='strict' and task=='joint'").iloc[:, :8].to_string(index=False))


if __name__ == "__main__":
    main()
