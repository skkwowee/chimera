"""First subsequent gun hit on the opener by recent engagement status. Development only."""

from functools import partial

import numpy as np
from history16 import OUT
from scipy.special import expit
from worldturntrade16 import aux, compare, run, turns


def response(
    rows,
    calls,
    d,
    r,
    q,
    use,
    split,
    train,
    fold,
    model,
    win,
    t,
    ix,
    k,
    f,
    current,
    pool,
    base,
    bomb,
    side,
    paths,
    *,
    extension=None,
):
    n = len(ix)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    prior = np.zeros((n, 4, 6))
    delay = np.full((n, 4), 65)
    for j, key in enumerate(r):
        l, h = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, a, b, gun, kind, hp = log[l:h].T
        dt = stamp - t["tick"][ix[j]] - 64
        emit = (kind == 2) & (gun == 1)
        hit = (kind == 0) & (gun == 1) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        past = (dt > -64) & (dt <= 0)
        source = a == k[j]
        for p, actor in enumerate(f[j]):
            mine = a == actor
            on = hit & mine & (b == k[j])
            delay[j, p] = dt[on & (dt > 0) & (dt <= 64)].min(initial=65)
            prior[j, p] = [
                (past & m).sum()
                for m in (
                    mine & emit,
                    source & emit,
                    on,
                    hit & source & (b == actor),
                    hit & source & (b != actor),
                    hit & mine & (b != k[j]),
                )
            ]
    np.testing.assert_array_equal(prior[:, :, 0], t["cues"][ix].sum(1)[q[:, None], f, 0])
    np.testing.assert_array_equal(prior[:, :, 2] + prior[:, :, 5], t["cues"][ix].sum(1)[q[:, None], f, 2])
    first = delay.min(1)
    tied = (delay == first[:, None]) & (first[:, None] <= 64)
    y = tied / tied.sum(1, keepdims=True).clip(1)
    quiet = (prior[:, :, 0] == 0) & (prior[:, :, 2] == 0)
    repeat = prior[:, :, 2] > 0
    masks = np.stack([quiet, ~(quiet | repeat), repeat], 2)
    assert (masks.sum(2) == 1).all()
    if extension is not None:
        return extension(rows, calls, d, r, q, use, split, train, fold, model, win, t, ix, k, f, y, first, masks)

    def groups(p):
        return (masks * p[:, :, None]).sum(1)

    obs = groups(y)
    event = y.sum(1)
    u = np.repeat(q, 4)
    z = np.log1p(prior)
    # Candidate and opener discharges plus the candidate's gun hits on other players.
    firing = z[:, :, [0, 1, 5]]
    local = z[:, :, [0, 1, 5, 2, 3]]
    # Same current geometry and ungated angular alignment in every path control.
    angle = np.exp(-t["angle"][ix][q[:, None], f, k[:, None]] / 16)

    def lane(mode):
        table = np.zeros_like(t["wall"], dtype=float)
        table[t["e"], t["i"], t["j"]] = t["options"][:, mode, :, 2].mean(1)
        clear = table[ix][q[:, None], f, k[:, None]]
        return np.concatenate([z, np.stack([angle, clear, clear * angle], 2)], 2)

    bank = dict(
        movement=lane(0),
        reverse=lane(1),
        teammate=lane(2),
        ungated=np.concatenate([z, angle[:, :, None]], 2),
        aim=z[:, :, :0],
        fire=firing,
        pair=local,
        full=z,
        peer=np.roll(z, 1, axis=1),
        ally=np.concatenate([local, z[:, :, 4:5] * quiet[:, :, None]], 2),
    )
    # Pair and other-victim counts are known at the read.
    context = np.c_[base, bomb * side[:, None], paths, current.max(1), bank["movement"].max(1)]
    target = 0.998 * win + 0.001

    def loss(p):
        return ((p - win) ** 2)[:, None]

    co = model(np.c_[context, obs], target, q)[fold]
    raw = (context * co[:, :-3]).sum(1)
    shift = expit(raw[:, None] + co[:, -3:]) - expit(raw)[:, None]
    winners = dict(direct=loss(expit((context * model(context, target, q)[fold]).sum(1))))
    scores = {}
    for name, v in bank.items():
        design = np.c_[pool, current.reshape(len(u), 2), v.reshape(len(u), v.shape[2])]
        beta = model(design, y.ravel(), u)
        rates = np.exp((design * beta[fold[u]]).sum(1)).reshape(-1, 4)
        p = rates / (1 + rates.sum(1, keepdims=True))
        g = groups(p)
        err = (g.sum(1) - event) ** 2
        scores[name] = np.c_[
            err + ((p - y) ** 2).sum(1),
            err,
            err + ((g - obs) ** 2).sum(1),
            (g - obs) ** 2,
            event * ((p / p.sum(1, keepdims=True) - y) ** 2).sum(1),
        ]
        winners[name] = loss(expit(raw) + (shift * g).sum(1))
        for label, mask in zip(
            ["any", "quiet", "fired", "repeat"], [np.ones_like(quiet), *masks.transpose(2, 0, 1)], strict=True
        ):
            prob = p * mask
            best = prob.argmax(1)
            for threshold in [0.25, 0.5]:
                take = use & (prob.max(1) >= threshold)
                ok = take & (y[q, best] == 1)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        role=label,
                        threshold=threshold,
                        reads=use.sum(),
                        candidates=mask[use].sum(),
                        events=(y * mask)[use].sum(),
                        ties=(use & (tied.sum(1) > 1)).sum(),
                        expected=prob[use].sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        ranked=((y[q, best] == 1) & use & mask[q, best]).sum(),
                        false=(take & ~ok).sum(),
                        forecast=prob.max(1)[take].sum(),
                        half=(ok & (first >= 32)).sum(),
                    )
                )
    tests = (
        [("movement", other) for other in ("reverse", "teammate", "ungated")]
        + [("full", key) for key in bank if key != "full"]
        + [("fire", "aim"), ("pair", "fire"), ("ally", "pair")]
    )
    compare(
        rows,
        d,
        r,
        use,
        64,
        "response",
        split,
        scores,
        tests,
        ["identity", "event", "state", "quiet", "fired", "repeat", "conditional_mass"],
    )
    for name, p in zip(["neural", "aux", "sham"], aux(context, win, event, train, fold, use)[:, :, 0].T, strict=True):
        winners[name] = loss(p)
    compare(
        rows,
        d,
        r,
        use,
        64,
        "value",
        split,
        winners,
        [
            ("movement", "direct"),
            ("movement", "full"),
            ("full", "direct"),
            ("full", "aim"),
            ("aux", "neural"),
            ("aux", "sham"),
            ("aux", "direct"),
        ],
        ["winner"],
    )
    print(split, obs[use].sum(0), flush=True)


if __name__ == "__main__":
    run(partial(turns, response=response), "worldreplystate16")
