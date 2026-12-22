"""Independent audit of the impact sightline survival residual.

Rebuild the Salal sample in native slot order from the Refugegrid
poses and raw Popfire event table, and recompute source/target
eligibility and direction at the injury tick. Only the cached static
wall and smoke indicators are reused. Check the deadline, all HP masks,
and the actual training target. Independently sum saved probabilities
by extracting two bits from every death-set index. Compare to the
separate cause channel and to replay labels, cross-check the previous
aggregate without reading its code. Development only.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development
from perception16 import frame


def load(name, *keys):
    with np.load(OUT / (name + "-local.npz")) as f:
        return {k: f[k] for k in (keys or f.files)}


def sample():
    d = development()[0]
    ev = load("popfire", "events")["events"]
    raw = load("refugegrid", "r", "tick", "start", "plant", "remaining", "off", "x", "j", "i")
    z = load(
        "salalbank",
        "r",
        "clock",
        "order",
        "e",
        "live",
        "dt",
        "hero",
        "threat",
        "geom",
        "pos",
        "alive",
        "roles",
        "context",
        "signal",
        "i",
        "j",
        "won",
    )
    h = load("viburnumstart", "e", "killer", "past", "ray", "info", "duel")
    death = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    assert len(np.unique(death[:, [0, 3]], axis=0)) == len(death)
    table = np.full((len(d), 10), 10**8)
    table[death[:, 0], death[:, 3]] = death[:, 1]
    x = raw["x"][:, raw["off"] == 0][:, 0]
    live = x[:, :, 5] > 0
    before = table[raw["r"]] > raw["tick"][:, None]
    n = len(live)
    b = np.arange(n)
    shooter = live[b, raw["i"]]
    teammate = (live & (np.arange(10) // 5 == raw["j"][:, None] // 5) & (np.arange(10) != raw["j"][:, None])).any(1)
    ix = np.flatnonzero(shooter & teammate & (live == before).all(1))
    eq = np.testing.assert_array_equal
    eq(ix, z["e"])
    eq(ix, h["e"])
    slot = np.arange(10)
    r = raw["r"][ix]
    tick = raw["tick"][ix]
    limit = raw["remaining"][ix]
    assert (tick >= raw["start"][ix] + 64).all() and (tick < raw["plant"][ix]).all()
    eq(r, z["r"])
    eq(tick, z["clock"])
    source, target = raw["i"][ix], raw["j"][ix]
    i = np.arange(len(ix))
    order = np.where(target[:, None] < 5, slot, (slot + 5) % 10)
    eq(order, z["order"])
    eq(source, order[i, z["threat"]])
    eq(target, order[i, z["hero"]])
    eq(z["context"][:, 3], ~live[ix, target])
    index = i[:, None], order
    valid = live[ix][index]
    delta = table[r][index] - tick[:, None]
    eq(delta, z["dt"])
    eq(valid, z["live"])
    eq(valid, z["alive"][:, :, 0])
    eq(valid, delta > 0)
    loss = (delta > 0) & (delta <= 128)
    eq(loss, h["killer"] < 6)
    assert not (loss & (delta > limit[:, None])).any()
    for col, age in enumerate([-32, -16, -8, 0]):
        pose = raw["x"][ix, np.where(raw["off"] == age)[0][0]][index]
        eq(pose, z["pos"][:, :, col])
    complete = limit >= 128
    hp = raw["x"][ix, np.where(raw["off"] == 128)[0][0]][index][:, :, 5] > 0
    hp_error = (hp != (delta > 128)) & complete[:, None]
    print("cohort", len(ix), "full horizon", sum(complete), "independent HP mismatches", hp_error.sum(), flush=True)
    x = pose
    same = slot[:, None] // 5 == slot // 5
    livepair = valid[:, :, None] & valid[:, None, :] & ~same
    geo = z["geom"][:, 3]
    distance = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=-1)
    sight = frame(x, x[:, :, 10] > 0)[1] & (geo[:, :, :, 1] > 0) & (geo[:, :, :, 2] == 0) & (x[:, :, 14, None] <= 0)
    eq(sight, geo[:, :, :, 3] > 0)
    beam = (0.65 * np.exp(-degrees(x) / 15) + 0.35 * np.exp(-distance / 650)) * sight
    active = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    weight = beam * active[:, :, None] * livepair
    np.testing.assert_allclose(
        weight, (0.65 * geo[:, :, :, 6] + 0.35 * geo[:, :, :, 7]) * active[:, :, None] * livepair, atol=2e-6
    )
    eligible = weight.max((1, 2)) > 0.5
    assert eligible.sum() == 7625
    first = weight.reshape(len(r), 100).argmax(1)
    a, b = np.divmod(first, 10)
    z.update(
        d=d,
        series=d.series.to_numpy()[r],
        limit=limit,
        complete=complete,
        hp=hp,
        loss=loss,
        eligible=eligible,
        weight=weight,
        livepair=livepair,
        a=a,
        b=b,
        sight=sight,
    )
    z["h"] = h
    return z


def distribution(z, name):
    f = load("viburnumstart-" + name)
    np.testing.assert_array_equal(f["e"], z["e"])
    np.testing.assert_array_equal(f["r"], z["r"])
    law = f["pred"][:, :1024].astype(float)
    np.testing.assert_allclose(law.sum(1), 1, atol=3e-6)
    assert (law >= 0).all()
    law /= law.sum(1, keepdims=True)
    codes = np.arange(1024)
    bits = (codes[:, None] >> np.arange(10)) % 2
    p = law @ bits
    q = f["pred"][:, 1024:1144].reshape(len(law), 10, 12).sum(2)
    z["cause_error"] = float(abs(p - q).max())
    np.testing.assert_allclose(p, q, atol=0.0005)
    assert np.max(p[~z["live"]]) < 1e-8
    survive = 1 - bits
    dual = law @ (survive[:, :, None] * survive[:, None, :]).reshape(1024, 100)
    prob = dual.reshape(-1, 10, 10)
    r = np.flatnonzero(z["eligible"])
    aa, bb = z["a"][r], z["b"][r]
    direct = np.zeros((len(r), 4))
    for a, b in set(zip(aa.tolist(), bb.tolist())):
        rows = np.where((aa == a) & (bb == b))[0]
        outcome = ((codes >> a) & 1) + 2 * ((codes >> b) & 1)
        direct[rows] = law[r[rows]] @ np.eye(4)[outcome]
    np.testing.assert_allclose(direct[:, 0], prob[r, aa, bb], atol=1e-10)
    print(
        name,
        "all live deaths p, y",
        p[z["live"]].mean(),
        z["loss"][z["live"]].mean(),
        "selected both live",
        direct[:, 0].mean(),
        flush=True,
    )
    z["later"] = f["pred"][:, 1024:1144].reshape(len(law), 10, 12)[:, :, 6:].sum(2)
    z["p0"] = law[:, 0]
    return prob


def leakage(z):
    # Invoke the production encoder on CPU without touching any weights.
    from unittest.mock import patch

    from ulmusbank16 import events
    from viburnumnet16 import BATCH, SEEDS, STEPS, K, V
    from viburnumstart16 import align, inputs, resources, splits, truth

    t = {
        k: z[k]
        for k in [
            "r",
            "i",
            "j",
            "order",
            "e",
            "clock",
            "dt",
            "pos",
            "geom",
            "signal",
            "roles",
            "alive",
            "context",
            "won",
            "live",
        ]
    }
    h = z["h"]
    eq = np.testing.assert_array_equal
    eq(V, np.arange(50) // 5)
    eq(K, (1 - V // 5) * 5 + np.arange(50) % 5)
    eq(truth(align(t), h)["index"], z["loss"].astype(int) @ (2 ** np.arange(10)))
    for k, v in events(t, 0).items():
        eq(h[k], v)
    d = z["d"]
    eq(resources(d, t).astype("f"), h["info"])

    # Change every stored later pose, ray history frame, event and label.
    # Current simulated future rays are fixed, not observations.
    def modified(src):
        out = dict(src)
        for k, axis in [("pos", 2), ("geom", 1), ("signal", 2), ("alive", 2)]:
            arr = src[k].copy()
            np.moveaxis(arr, axis, 0)[1 if k == "alive" else 4 :] = 0
            out[k] = arr
        out["dt"] = np.zeros_like(src["dt"])
        out["won"] = ~src["won"].astype(bool)
        return out

    hh = dict(h, killer=h["killer"] * 0, duel=h["duel"] * 0)
    with patch("ulmusnet16.tensor", np.asarray):
        ref = inputs(align(t), h, h["info"], "joint")
        other = inputs(align(modified(t)), hh, resources(d, modified(t)).astype("f"), "joint")
    for x, y in zip(ref, other, strict=True):
        eq(x, y)
    # Rebuild fold extraction and sampling scheme without training.
    tr, te = splits(d, t, "strict")
    assert not (tr & te).any() and (te.sum(0) == 1).all()
    assert not any(set(z["series"][a]) & set(z["series"][b]) for a, b in zip(tr, te, strict=True))
    size = te.sum(1).max()
    book = np.stack([np.resize(np.flatnonzero(v), size) for v in te])
    eq(book[np.arange(size) < te.sum(1)[:, None]][np.argsort(np.where(te)[1])], np.arange(len(t["r"])))
    weights = te.sum(1) / (te.sum())
    keep = z["eligible"]
    at = np.where(keep)[0]
    y = (z["dt"][at, z["a"][at]] > 128) & (z["dt"][at, z["b"][at]] > 128)
    never = np.zeros(len(keep), bool)
    never[at] = y

    def rate(rows):
        return np.average((rows @ never.astype(float)) / (rows @ keep.astype(float)), weights=weights)

    draw = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ids = np.stack([rng.choice(np.flatnonzero(v), STEPS * BATCH) for v in tr])
        draw.append(np.average(never[ids].sum(1) / keep[ids].sum(1), weights=weights))
    print(
        "strict", len(tr), tr.sum(1).min(), tr.sum(1).max(), "train eligible both", rate(tr), "draws", draw, flush=True
    )
    return dict(
        folds=len(tr),
        min_training=tr.sum(1).min(),
        max_training=tr.sum(1).max(),
        draw_count=STEPS * BATCH,
        training_rate=rate(tr),
        sampled_rate=np.mean(draw),
    )


def main():
    z = sample()
    audit = leakage(z)
    len(z["r"])
    k = np.flatnonzero(z["eligible"])
    a, b = z["a"][k], z["b"][k]
    eligible = (k, a, b)
    death = z["loss"]
    t = z["dt"]
    fatal = t[k, z["hero"][k]] == 0
    complete = z["complete"][k]
    triple = z["livepair"]
    top = np.zeros_like(triple)
    top[eligible] = True
    pair = np.minimum(a, b) * 10 + np.maximum(a, b)
    rounds = z["r"][k]
    tick = z["clock"][k]
    rows = []

    # Repeated choices of one pair or overlapping windows can exaggerate a gap.
    def separate(group, delay):
        seen = {}
        use = np.zeros(len(k), bool)
        for idx in np.lexsort((k, tick, group)):
            if tick[idx] - seen.get(group[idx], -(10**9)) > delay:
                use[idx] = True
                seen[group[idx]] = tick[idx]
        return use

    def slice_mask(mask):
        return k[mask], a[mask], b[mask]

    labels = (~death[eligible[0], eligible[1]]) & (~death[eligible[0], eligible[2]])
    hp = z["hp"][k, a] & z["hp"][k, b]
    hp_err = (hp != labels) & complete
    focal = ((z["hero"][k] == a) & (z["threat"][k] == b)) | ((z["hero"][k] == b) & (z["threat"][k] == a))
    print("pair HP errors", hp_err.sum(), "eligible", len(k), "full", complete.sum(), flush=True)
    for name in ["strict-joint", "strict-unary", "strict-still", "clean-joint", "teams-joint", "maps-joint"]:
        prob = distribution(z, name)
        cases = dict(
            selected=eligible,
            first=slice_mask(separate(rounds, 10**7)),
            fatal=slice_mask(fatal),
            nonfatal=slice_mask(~fatal),
        )
        if name == "strict-joint":
            cases.update(
                source_slot=(k, a, a),
                target_slot=(k, b, b),
                wounded_slot=(k[~fatal], z["hero"][k[~fatal]], z["hero"][k[~fatal]]),
                attacker_slot=(k, z["threat"][k], z["threat"][k]),
                eligible_sight=np.where(z["eligible"][:, None, None] & z["sight"] & triple),
                complete=slice_mask(complete),
                short=slice_mask(~complete),
                hp_agrees=slice_mask(complete & ~hp_err),
                same_pair_first=slice_mask(separate(rounds * 100 + pair, 10**7)),
                separated=slice_mask(separate(rounds, 128)),
                unique_tick=slice_mask(separate(rounds, 0)),
                focal=slice_mask(focal),
                other=slice_mask(~focal),
                v_first=slice_mask(a < 5),
                v_second=slice_mask(a >= 5),
                active=np.where(z["weight"] > 0.5),
                any_sight=np.where(z["sight"] & triple),
                off_sight=np.where(~z["sight"] & triple),
                all_live_pairs=np.where(triple),
                all_live_slots=(lambda i, j: (i, j, j))(*np.where(z["live"])),
                unselected=np.where(triple & ~(top | top.transpose(0, 2, 1))),
                first_horizon=slice_mask(separate(rounds, 10**7) & complete),
            )
            # Independent scalar checks on the prior table, and no selected player is dead at impact.
            prior = pd.read_csv(OUT / "piedmontitepair.csv")
            old = prior.query("split=='strict' and scope=='all' and model=='joint'").iloc[0]
            np.testing.assert_allclose(
                [old.neither_obs, old.neither_pred], [labels.mean(), prob[eligible].mean()], atol=1e-8
            )
            assert not (t[k, a] <= 0).any() and not (t[k, b] <= 0).any()
            print("all ten no-death", z["p0"].mean(), (~death.any(1)).mean(), flush=True)
        for scope, (index, i, j) in cases.items():
            actual = (~death[index, i]) & (~death[index, j])
            pred = prob[index, i, j]
            diff = pred - actual
            ci, ser = pd.factorize(z["series"][index])
            mass = np.bincount(ci)
            add = np.bincount(ci, diff)
            boot = np.random.default_rng(1066).multinomial(len(ser), np.ones(len(ser)) / len(ser), 2000)
            lo, hi = np.quantile(boot @ add / (boot @ mass), [0.025, 0.975])

            def avg(v, index=index, i=i, j=j):
                return 0.5 * (v[index, i].mean() + v[index, j].mean())

            # Per-member marginal gap and excess correlation error in joint survival.
            p = 1 - np.diagonal(prob, axis1=1, axis2=2)
            prod = np.where(i == j, pred, (1 - p[index, i]) * (1 - p[index, j]))
            late = death & (t >= 80)
            observed_late = avg(late)
            predicted_late = avg(z["later"])
            observed_loss = avg(death)
            predicted_loss = avg(p)
            # For genuine pairs: P(both survive)=1-P(d1)-P(d2)+P(both die).
            joint_loss_obs = (death[index, i] & death[index, j]).mean()
            joint_loss_pred = pred.mean() - 1 + 2 * predicted_loss
            np.testing.assert_allclose(
                diff.mean(), 2 * (observed_loss - predicted_loss) + joint_loss_pred - joint_loss_obs, atol=1e-8
            )
            rows.append(
                dict(
                    model=name,
                    scope=scope,
                    n=len(index),
                    rounds=np.unique(z["r"][index]).size,
                    series=len(ser),
                    positive=(add > 0).sum(),
                    actual=actual.mean(),
                    pred=pred.mean(),
                    gap=diff.mean(),
                    low=lo,
                    high=hi,
                    macro=(add / mass).mean(),
                    independent=prod.mean(),
                    death_observed=observed_loss,
                    death_predicted=predicted_loss,
                    early_observed=observed_loss - observed_late,
                    early_predicted=predicted_loss - predicted_late,
                    late_observed=observed_late,
                    late_predicted=predicted_late,
                    joint_loss_obs=joint_loss_obs,
                    joint_loss_pred=joint_loss_pred,
                    max_cause_difference=z["cause_error"],
                    **(
                        dict(audit, full_hp_pair_errors=hp_err.sum(), full_hp_pairs=complete.sum())
                        if name == "strict-joint" and scope == "selected"
                        else {}
                    ),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "allaniteaudit.csv", index=False, float_format="%.9f")
    print(frame.iloc[:12, :11].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
