"""Pre-kill motion and shared sight for delayed trades. Development only."""

from functools import partial

import numpy as np
from gapcorner16 import paths
from scipy.special import expit
from worldrevenge16 import degrees, fit, joint, main, rays, rotate


def prepare(d, now, past, age, live, k, u, i, j, full):
    assert (past[:, :, 5][live] > 0).all()
    e, a, b, probe = paths(d, now, past)
    np.testing.assert_array_equal([e, a, b], [u, i, j])
    wall, smoke = rays(d, past, (age - 16) / 64)
    clear = wall & ~smoke & (past[:, :, 14, None] < 0.1)
    oldaim = np.exp(-degrees(past) / 16)
    old = oldaim * clear
    side = np.arange(10) // 5
    # A candidate's strongest other live teammate on the same target.
    mates = live[u] & (side == i[:, None] // 5) & (np.arange(10) != i[:, None])
    assert mates.any(1).all()
    support = (old[u, :, j] * mates).max(1)
    peer = rotate(live)[u, i]
    assert (peer != i).all()
    turn = (now[:, :, 3:5] - past[:, :, 3:5] + 180) % 360 - 180

    def extrapolate(delta):
        z = now.copy()
        z[:, :, 3:5] += delta.clip(-35, 35) * 0.5
        return np.exp(-degrees(z) / 16)[u, i, j]

    history = np.c_[clear[u, i, j], oldaim[u, i, j], old[u, i, j], old[u, j, i]]
    common = np.c_[support, support * old[u, i, j], support * full[:, 10]]
    corner = np.c_[full, probe[:, 3:, :2, 2].reshape(len(u), -1)]
    opts = dict(timed=full, corner=corner, history=np.c_[corner, history], support=np.c_[corner, history, common])
    for idx, (name, delta) in enumerate(
        [("motion", turn), ("reverse", -turn), ("peer", turn[np.arange(len(d))[:, None], rotate(live)])]
    ):
        opts[name] = np.c_[corner, probe[:, idx, :2, :].reshape(len(u), -1), extrapolate(delta)]
    opts["both"] = np.c_[opts["motion"], history, common]
    return partial(study, opts)


def study(
    opts,
    split,
    masks,
    ids,
    full,
    u,
    slot,
    first,
    labels,
    truth,
    lag,
    y,
    design,
    p,
    report,
    calls,
    *,
    comparisons=None,
    detail=False,
    forecasts=None,
):
    rev = labels[u, slot] == 1
    late = (truth == 1) & (lag >= 32)
    target = np.where(late, first + 100, np.where(first == 100, 200, first))
    n = len(y)
    ix = np.arange(n)
    actor = first // 10
    code = np.eye(5)[:, 1:]
    branch = np.where(late, 4, truth)
    _, co = fit(np.c_[design, code[branch]], y, None, ids, masks=masks, coefficients=True)
    w = design.shape[1]
    value = expit((design * co[:, :w]).sum(1, keepdims=True) + co[:, w:] @ code.T)
    scores = {}
    for name, z in opts.items():
        if forecasts is not None:
            timed = forecasts[name]
        else:
            extended = np.vstack([np.c_[z, np.zeros_like(z)], np.c_[z[rev], z[rev]]])
            timed = joint(extended, np.r_[u, u[rev]], np.r_[slot, slot[rev] + 100], target, masks, slots=200)
        prob = np.zeros((n, 10))
        prob[u[rev], slot[rev] // 10] = timed[u[rev], 100 + slot[rev]]
        mass = np.column_stack([(timed[:, :100] * (labels[:, :100] == c)).sum(1) for c in range(4)] + [prob.sum(1)])
        mass[:, 0] += timed[:, 200]
        np.testing.assert_allclose(mass.sum(1), 1)
        scores[name] = {
            "late": ((prob - np.eye(11)[actor, :10] * late[:, None]) ** 2).sum(1) + (prob.sum(1) - late) ** 2,
            "winner": ((value * mass).sum(1) - y) ** 2,
            "event": ((mass - np.eye(5)[branch]) ** 2).sum(1),
        }
        for c, key in enumerate(["none", "fast", "other", "follow", "delayed"]):
            scores[name][key] = (mass[:, c] - (branch == c)) ** 2
        if detail:
            anyprob = prob.copy()
            anyprob[u[rev], slot[rev] // 10] += timed[u[rev], slot[rev]]
            for key, v, positive in [("any", anyprob, truth == 1), ("late", prob, late)]:
                incidence = v.sum(1)
                assert ((incidence > 0) & (incidence < 1)).all()
                conditional = v / incidence[:, None]
                np.testing.assert_allclose(conditional.sum(1), 1)
                scores[name][key + "_id"] = ((conditional - np.eye(11)[actor, :10]) ** 2).sum(1)
                if key == "any":
                    scores[name]["occurrence"] = (incidence - positive) ** 2
                    scores[name]["named"] = ((v - np.eye(11)[actor, :10] * positive[:, None]) ** 2).sum(1) + (
                        incidence - positive
                    ) ** 2
        choice = prob.argmax(1)
        confidence = prob[ix, choice]
        for budget in [100, 220]:
            sel = np.argsort(-confidence)[:budget]
            hit = late[sel] & (choice[sel] == actor[sel])
            calls.append(
                dict(
                    split=split,
                    model=name,
                    budget=budget,
                    positive=late.sum(),
                    correct=hit.sum(),
                    expected=confidence[sel].sum(),
                    early=((truth[sel] == 1) & ~late[sel]).sum(),
                    wrong=(late[sel] & ~hit).sum(),
                    no_trade=(truth[sel] != 1).sum(),
                    median_seconds=np.median(lag[sel][hit]) / 64,
                )
            )
    for a, b in comparisons or [
        ("corner", "timed"),
        ("history", "corner"),
        ("support", "history"),
        ("motion", "corner"),
        ("motion", "reverse"),
        ("motion", "peer"),
        ("both", "motion"),
        ("both", "timed"),
        ("motion", "timed"),
    ]:
        for task in scores[a]:
            if task.endswith("_id"):
                report(task, a, b, scores[a][task], scores[b][task], subset=late if task == "late_id" else truth == 1)
            else:
                report(task, a, b, scores[a][task], scores[b][task])
    print(split, flush=True)
    return scores


if __name__ == "__main__":
    main(prepare=prepare, prefix="worldrevmove16")
