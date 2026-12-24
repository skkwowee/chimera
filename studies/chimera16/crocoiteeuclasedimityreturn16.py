"""Given the next duel identities, who could answer within two seconds? Offline diagnostic only."""

import numpy as np
import pandas as pd
from crocoiteeuclasedimitycache16 import data
from crocoiteeuclasedimitysupport16 import fit, folds, pop, read, store, weave
from crocoiteeuclaseheddlefield16 import axis, project
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasespoolfield16 import bearings
from crocoiteeuclasevoilefuture16 import OUT


def features(a, f, e, h, idx, alt):
    i = e[h]
    sender = f["sender"][idx]
    receiver = f["receiver"][idx]
    x = a["x"]
    j = a["u"][idx]
    v = a["v"][idx]
    pos = x[:, -1, :, 2:5]
    buddy = a["victim"][i]
    sep = np.linalg.norm(pos[i, j] - pos[i, buddy], axis=1)
    baseline = np.c_[
        f["space"][sender], f["move"][sender], f["space"][receiver, 4:7], f["near"][idx], np.exp(-sep / 500)
    ]
    yield "base", baseline
    reverse = np.full((len(x), 10, 10), -1)
    reverse[a["i"], a["u"], a["v"]] = np.arange(len(a["i"]))
    other = reverse[i, v, j]
    assert (other >= 0).all()
    focus = f["focus"][idx]
    clear = f["clear"][idx]
    state = np.c_[baseline, focus, clear, focus * clear, f["focus"][other], f["clear"][other]]
    yield "now", state
    path = read("sweep", store)

    def add(tag):
        line = path[tag][idx]
        return np.c_[line[:, :2].mean(1), line[:, 2:].mean(1), line.mean(1) * focus]

    motion = add("drift")
    yield "motion", np.c_[state, motion]
    lag = read("lag", pop)["lag"][idx]
    yield "lag", np.c_[state, lag[:, :2].mean(1), lag[:, 2:].mean(1), lag.mean(1) * focus]
    yield "back", np.c_[state, add("back")]
    yield "swap", np.c_[state, motion[alt]]
    past = project(axis(x[:, 0])[i, j], bearings(x[e, 0])[h, j, v])
    prev = np.exp(-past / 15)
    was = a["wall32"][i, j, v] & ~a["smoke32"][i, j, v]
    fire, step = a["cues"][i, :16, v].any(1).T
    turn = focus - prev
    act = np.c_[prev, was, fire, step, turn * fire, turn * step, turn * was]
    yield "action", np.c_[state, motion, act]
    yield "fake", np.c_[state, motion, act[alt]]
    yield "cue", np.c_[state, motion, act[:, :4]]


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    i, j, v = a["i"], a["u"], a["v"]
    idx = np.flatnonzero(a["yes"][i] & (a["actor"][i] == v) & (a["victim"][i] != j))
    e, h, count = np.unique(i[idx], return_inverse=True, return_counts=True)
    alt = np.arange(len(h)) + 1
    alt[count.cumsum() - 1] = count.cumsum() - count
    assert (h[alt] == h).all()
    y = j[idx] == a["responder"][e[h]]
    yes = np.bincount(h, y)
    np.testing.assert_array_equal(yes, a["reply"][e] <= 128)
    r = a["r"][e]
    core = e < len(src)
    key = r.astype(np.int64) * 10**7 + a["tick"][e] + a["dt"][e]

    def unique_event(sign):
        mask = core & (count > 1)
        ids = np.flatnonzero(mask)
        order = ids[np.argsort(sign * a["dt"][e[ids]])]
        picked = order[np.unique(key[order], return_index=True)[1]]
        return np.isin(np.arange(len(e)), picked)

    first = unique_event(-1)
    last = unique_event(1)
    print(first.sum(), yes[first].sum(), np.median(a["dt"][e[first]]), np.median(a["dt"][e[last]]))
    rows = []
    vals = {}
    for name, x in features(a, f, e, h, idx, alt):
        for k, tr, te in folds(b, a["src"][e]):
            p = fit(x, y, h, r, tr, te)
            event = np.bincount(h, p)
            slot = (event - yes) ** 2 + np.bincount(h, (p - y) ** 2)
            cond = np.bincount(h, (p / event[h] - y) ** 2)
            vals.setdefault(k, {})[name] = np.c_[(event - yes) ** 2, slot, cond]
    tests = [
        ("now", "base"),
        ("motion", "now"),
        ("motion", "back"),
        ("motion", "lag"),
        ("motion", "swap"),
        ("action", "motion"),
        ("action", "fake"),
        ("action", "cue"),
    ]
    for k, scores in vals.items():
        for tag, mask in [
            ("all", core),
            ("multiple", core & (count > 1)),
            ("lead", core & (a["dt"][e] > 32)),
            ("first", first),
            ("last", last),
            ("multi_lead", core & (count > 1) & (a["dt"][e] > 32)),
        ]:
            compare(
                rows, d, r, mask, 0, tag, k[:-1], {n: w[:, :2] for n, w in scores.items()}, tests, ["trade", "slot"]
            )
        compare(
            rows,
            d,
            r,
            first & (yes > 0),
            0,
            "first_identity",
            k[:-1],
            {n: w[:, 2:] for n, w in scores.items()},
            tests,
            ["responder"],
        )
        compare(
            rows,
            d,
            r,
            core & (count > 1) & (yes > 0),
            0,
            "identity",
            k[:-1],
            {n: w[:, 2:] for n, w in scores.items()},
            tests,
            ["responder"],
        )
    print(core.sum(), yes[core].sum(), sum(core & (count > 1)), yes[core & (count > 1)].sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedimityreturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
