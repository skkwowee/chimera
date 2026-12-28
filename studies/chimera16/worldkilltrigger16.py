"""Event-triggered forecast at the first unique opposing gun kill after +32. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldcasualtypair16 import OUT, aux, compare, fit, folds, load_forecasts, main


def trigger(
    t,
    ix,
    log,
    d,
    r,
    q,
    k,
    v,
    role,
    win,
    victim,
    pooled,
    context,
    a,
    b,
    bank,
    *,
    pose=None,
    output="worldkilltrigger16",
    landmark=None,
):
    n = len(q)
    a, b = a.reshape(n, 40), b.reshape(n, 40)
    start = np.zeros(n, int)
    shooter = np.full(n, -1)
    lost = np.full(n, -1)
    target = np.zeros_like(a, float)
    wait = np.zeros(n, int)
    counts = np.zeros((n, 10, 3))
    hurt = np.zeros((n, 10, 10))
    with np.load(OUT / "demosound-local.npz") as file:
        audio = file["available"][r]
    for j, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, s, h, gun, kind, hp = log[lo:hi].T
        age = stamp - t["tick"][ix[j]]
        ids = np.flatnonzero((age > 32) & (age <= 160) & (kind == 1))
        if not len(ids):
            continue
        p = ids[0]
        if (
            age[p] >= 160
            or (age[ids] == age[p]).sum() != 1
            or not gun[p]
            or not ((a[j] == s[p]) & (b[j] == h[p])).any()
        ):
            continue
        start[j] = age[p]
        shooter[j], lost[j] = s[p], h[p]
        past = (age > 32) & (age <= age[p]) & (s >= 0) & (s < 10)
        fire = past & (kind == 2) & (gun == 1)
        step = past & (kind == 3) & audio[j]
        for col, m in enumerate([fire, step, fire & (age > age[p] - 16)]):
            np.add.at(counts[j, :, col], s[m], 1)
        hit = past & (kind == 0) & (gun == 1) & (hp > 0) & (h >= 0) & (h < 10)
        np.add.at(hurt[j], (s[hit], h[hit]), hp[hit] / 100)
        if len(ids) > 1:
            z = ids[1]
            if gun[z] and (age[ids] == age[z]).sum() == 1 and h[p] not in (s[z], h[z]):
                target[j] = (a[j] == s[z]) & (b[j] == h[z])
                wait[j] = age[z] - age[p]
    keep = start > 0
    delay = 0
    if landmark is not None:
        keep, delay, pose = landmark(d, r, log, t["tick"][ix] + start, start, shooter, lost, keep, wait, target, b)
        assert (start[keep] + delay < 160).all()
        assert (wait[keep][target[keep].any(1)] > delay).all()
        wait = np.maximum(wait - delay, 0)
    r, k, win, start, shooter, lost, a, b, target, counts, hurt, audio, wait, context = [
        x[keep] for x in (r, k, win, start, shooter, lost, a, b, target, counts, hurt, audio, wait, context)
    ]
    q = np.arange(len(r))
    legal = (a != lost[:, None]) & (b != lost[:, None])
    assert not target[~legal].any()
    u, e = np.where(legal)
    i, j = a[u, e], b[u, e]
    label = target[u, e]
    z = bank["all"].reshape(n, 40, -1)[keep][u, e]
    side = shooter // 5 == k // 5
    clock = (160 - start - delay) / 128
    prefix = np.c_[np.ones(len(r)), side, clock, np.log(clock), shooter == k, lost == k]
    repeat = i == shooter[u]
    trade = j == shooter[u]
    masks = np.stack([repeat, trade, (i // 5 == shooter[u] // 5) & ~repeat, (i // 5 != shooter[u] // 5) & ~trade], 1)
    assert (masks.sum(1) == 1).all()

    def group(prob):
        out = np.zeros((len(r), 4))
        np.add.at(out, u, prob[:, None] * masks)
        return out

    obs = group(label)
    x = np.c_[prefix[u], masks[:, :3], z[:, 4:]]
    recent = np.c_[np.log1p(counts[u, i]), np.log1p(counts[u, j]), audio[u]]
    damage = np.c_[hurt[u, i, j], hurt[u, j, i], hurt.sum(1)[u, i], hurt.sum(1)[u, j]]
    # Keep the observed kill fixed and rotate only the updates among survivors.
    peer = np.zeros((len(r), 10), int)
    for row in q:
        for team in [0, 1]:
            live = np.setdiff1d(np.arange(team * 5, team * 5 + 5), [lost[row], t["v"][ix[keep][row]]])
            peer[row, live] = np.roll(live, 1)
    index = np.full((len(r), 10, 10), -1)
    index[u, i, j] = np.arange(len(u))
    alt = index[u, peer[u, i], peer[u, j]]
    assert (alt >= 0).all() and (i != i[alt]).all() and (j != j[alt]).all()
    cues = np.c_[recent, damage]
    # Use the latest cached snapshot strictly before the trigger, never +64 for a +64 kill.
    latest = ix[keep].copy()
    later = start > 64
    ids = np.flatnonzero(t["age"] == 64)
    latest[later] = ids[np.searchsorted(t["g"][ids], t["g"][latest[later]])]
    np.testing.assert_array_equal(t["r"][latest], r)
    assert (t["age"][latest] < start).all()
    state = t["now"][latest]
    clear = t["wall"][latest] & ~t["smoke"][latest] & (state[:, :, 14, None] < 0.1)
    angle = np.exp(-t["angle"][latest] / 16)
    grid = np.full(t["wall"].shape, -1)
    grid[t["e"], t["i"], t["j"]] = np.arange(len(t["e"]))
    edge = grid[latest[u], i, j]
    assert (edge >= 0).all()

    def geometry(mode):
        ray = t["options"][edge, mode, :, 2].mean(1)
        near = np.exp(-np.linalg.norm(state[u, i, :3] - state[u, j, :3], axis=1) / 600)
        geom = np.c_[
            near,
            clear[u, i, j],
            clear[u, j, i],
            angle[u, i, j],
            angle[u, i, j] * clear[u, i, j],
            angle[u, j, i] * clear[u, j, i],
        ]
        out = z.copy()
        out[:, 11:17] = geom
        out[:, -2:] = np.c_[ray, ray * angle[u, i, j]]
        if mode == 0:
            np.testing.assert_allclose(out[~later[u]], z[~later[u]], atol=1e-6)
        return np.c_[prefix[u], masks[:, :3], out[:, 4:], cues]

    features = dict(
        refresh=geometry(0),
        reverse=geometry(1),
        clock=np.c_[prefix[u], masks[:, :3]],
        frozen=x,
        fire=np.c_[x, recent],
        damage=np.c_[x, damage],
        updated=np.c_[x, cues],
        peer=np.c_[x, cues[alt]],
    )
    summary = np.zeros((len(r), cues.shape[1]))
    np.maximum.at(summary, u, cues)
    refreshed = features["refresh"][:, : -cues.shape[1]]
    geometry_max = np.zeros((len(r), 8))
    np.maximum.at(geometry_max, u, np.c_[refreshed[:, 16:22], refreshed[:, -2:]])
    base = np.c_[context, prefix[:, 1:], summary, geometry_max]
    integrate = None
    if pose is not None:
        features, base, pose_tests, pose_values, *hooks = pose(
            d, r, q, t["tick"][ix[keep]] + start, shooter, lost, state, peer, u, i, j, clear, features, base
        )
        if hooks:
            (integrate,) = hooks
    rows, calls = [], []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        assert not (train & test).any()
        fold = test.argmax(0)

        def model(x, y, idx=q, train=train, fold=fold):
            return np.vstack(
                [fit(x, y, idx, train[l : l + 3].astype(float), True, pen=30) for l in range(0, len(train), 3)]
            )[fold]

        def loss(p):
            return ((p - win) ** 2)[:, None]

        y = 0.998 * win + 0.001
        co = model(np.c_[base, obs], y)
        raw = (base * co[:, :-4]).sum(1)
        shift = expit(raw[:, None] + co[:, -4:]) - expit(raw)[:, None]
        winners = dict(direct=loss(expit((base * model(base, y)).sum(1))))
        predictions = {}
        scores = {}
        names = ["repeat", "trade", "same_side", "other_side"]
        for name, design in features.items():
            beta = model(design, label, u)
            rates = np.exp((design * beta[u]).sum(1))
            prob = rates / (1 + np.bincount(u, weights=rates)[u])
            if integrate is not None:
                predictions[name] = prob
            g = group(prob)
            diff = g - obs
            no = diff.sum(1) ** 2
            scores[name] = np.c_[no + (diff**2).sum(1), no + np.bincount(u, weights=(prob - label) ** 2), no, diff**2]
            winners[name] = loss(expit(raw) + (shift * g).sum(1))
            for col, kind in enumerate(names):
                for cutoff in [0.1, 0.25, 0.5]:
                    take = use & (g[:, col] >= cutoff)
                    ok = take & (obs[:, col] == 1)
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            role=kind,
                            threshold=cutoff,
                            reads=use.sum(),
                            events=obs[use, col].sum(),
                            expected=g[use, col].sum(),
                            calls=take.sum(),
                            correct=ok.sum(),
                            false=(take & ~ok).sum(),
                            forecast=g[take, col].sum(),
                            half=(ok & (wait >= 32)).sum(),
                            one=(ok & (wait >= 64)).sum(),
                        )
                    )
        if integrate is not None:
            for key, estimate in integrate(
                model, base, y, u, k, i, j, masks, label, predictions, partition=(train, fold, use, split)
            ).items():
                assert key not in winners and estimate.shape == win.shape
                winners[key] = loss(estimate)
        tests = [("updated", name) for name in features if name != "updated"] + [
            ("frozen", "clock"),
            ("fire", "frozen"),
            ("damage", "frozen"),
        ]
        tests.append(("refresh", "reverse"))
        if pose is not None:
            tests = pose_tests
        compare(
            rows,
            d,
            r,
            use & later,
            32,
            "later",
            split,
            scores,
            [("refresh", "updated"), ("refresh", "reverse")] if pose is None else pose_tests,
            ["joint", "pair", "event", *names],
        )
        compare(rows, d, r, use, 32, "trigger", split, scores, tests, ["joint", "pair", "event", *names])
        for name, p in zip(
            ["neural", "aux", "sham"], aux(base, win, obs[:, 1], train, fold, use)[:, :, 0].T, strict=True
        ):
            winners[name] = loss(p)
        compare(
            rows,
            d,
            r,
            use,
            32,
            "value",
            split,
            winners,
            [
                *(pose_values if pose is not None else []),
                ("refresh", "direct"),
                ("refresh", "updated"),
                ("updated", "direct"),
                ("updated", "frozen"),
                ("aux", "neural"),
                ("aux", "sham"),
                ("aux", "direct"),
            ],
            ["winner"],
        )
        print(split, use.sum(), obs[use].sum(0), flush=True)
    for key, values in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(values).to_csv(OUT / f"{output}_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(trigger, edges=True)
