"""Do responses to the same killer depend on each other?

Score the complete set of responders at each teammate death, including
none. Test learned interaction separately from individual rates. Fit
by iterative proportional fitting (IPF): take a model's probabilities
over sets and multiply by single-actor factors until each marginal
equals a fixed value. Use a rotation of the same dependence among
living slots as a control. No labels enter these transformations.
Uniform pair penalties and bonuses supply a
sensitivity to exclusion or joint activity unrelated to actor identity.
Count-only spreads each event's fitted mass uniformly over all subsets
with the same cardinality before restoring the same marginals. It keeps
the original model's count information in the initialization only.
All predictions use held development series or maps. The interaction
prior itself is the mean of three seeded fits, so it may contain
dependencies beyond the fitted pair terms.

Score the implied eleven states and the first response integrated over
sets. When replacing the set distribution only, hold the mean Pulse
conditional probabilities and outcome prices fixed. This differs from
averaging seed-wise joint probabilities. A constant treatment of the
empty set protects exact zero probability for absent helpers. All
reported intervals resample series with predictions fixed. Ordered
contact and trade diagnostics cannot infer hearing or communication.
"""

import numpy as np
import pandas as pd
from ebonynet16 import BIT, MAIN, MANY, SPLITS, TEST, path, target
from history16 import OUT, development
from rotateroute16 import bootstrap
from sumacnet16 import path as old
from sumacscore16 import alerts, digest, source


def product(p):
    v = np.where(BIT[None], p[:, None], 1 - p[:, None])
    return v.prod(2)


def rotate(p, n):
    perm = (np.arange(4)[None] + 1) % n[:, None]
    perm = np.where(np.arange(4)[None] < n[:, None], perm, np.arange(4))
    mask = 1 << perm
    index = mask @ BIT.T.astype(int)
    np.testing.assert_array_equal(np.sort(index, 1), np.broadcast_to(np.arange(16), index.shape))
    return np.take_along_axis(p, index, 1)


def rake(q, rate):
    p = q.copy()
    for _ in range(128):
        for j in range(4):
            take = BIT[:, j] > 0
            total = p[:, take].sum(1)
            p[:, take] *= (rate[:, j] / total.clip(min=1e-25))[:, None]
            p[:, ~take] *= ((1 - rate[:, j]) / p[:, ~take].sum(1).clip(min=1e-25))[:, None]
        if np.abs(p @ BIT - rate).max() < 2e-9:
            break
    np.testing.assert_allclose(p @ BIT, rate, atol=2e-6)
    return p


def joint(p):
    return dict(
        subset=p,
        member=p @ BIT,
        count=np.stack([p[:, BIT.sum(1) == v].sum(1) for v in range(5)], 1),
        multi=p[:, MANY].sum(1),
        link=1 - p[:, 0],
        two=p[:, BIT.sum(1) == 2],
        zero=p[:, 0],
    )


def load(s, t, k, v):
    with np.load(path(s, v)) as f:
        for key in ("r", "e"):
            np.testing.assert_array_equal(t[key][k], f[key])
        return {key: f[key].astype(float) for key in ("sets", "final", "win", "first", "end", "price")}


def infer(p, model, replace):
    first = (p[:, 1:, None] * model["first"]).sum(1)
    opening = np.c_[first, p[:, 0]]
    if replace:
        final = np.c_[p[:, 0], (p[:, 1:, None] * model["end"]).sum(1)]
        win = (final * model["price"]).sum(1)
    else:
        final = model["final"]
        win = model["win"]
    np.testing.assert_allclose(final.sum(1), 1, atol=2e-6)
    np.testing.assert_allclose(opening.sum(1), 1, atol=2e-6)
    np.testing.assert_allclose(final[:, 5:].sum(1), p[:, MANY].sum(1), atol=2e-6)
    return {**digest(opening, final, win), **joint(p)}


def law(s, t, k, loc, live):
    preds = {}
    for key in MAIN + (TEST if s == "strict" else ()):
        model = load(s, t, k, key)
        preds[key] = infer(model["sets"], model, False)
    pulse = load(s, t, k, "pulse")
    pair = preds["pair"]["subset"]
    # The correlation control remaps the entire distribution, then
    # restores the same individual probabilities.
    rotated = rotate(pair, live.sum(1))
    marginal = preds["pulse"]["member"]
    base = product(marginal)
    independent = product(preds["pair"]["member"])
    settings = dict(
        fixed=base,
        raw=independent,
        interact=rake(pair, marginal),
        wrong_pair=rake(rotated, marginal),
        pair_fixed=pair,
        uniform=product(live * 0.10),
    )
    count = BIT.sum(1)
    pairs = count * (count - 1) / 2
    mass = np.zeros_like(pair)
    for j in range(5):
        members = count == j
        mass[:, members] = pair[:, members].mean(1, keepdims=True)
    settings.update(
        penalty=rake(base * np.exp(-0.50 * pairs)[None], marginal),
        bonus=rake(base * np.exp(0.50 * pairs)[None], marginal),
        count_only=rake(mass, marginal),
    )
    if s == "strict":
        for key in ("fire", "touch", "path"):
            settings[key] = product(t[key + "_link"][loc] * live)
        # Match Fire's individual rates exactly in the interaction
        # comparison, clipping only to ensure full support on live slots.
        ridge = t["fire_link"][loc].clip(0.0001, 0.9999) * live
        rate = (ridge + marginal) * 0.5
        settings.update(
            ridge=product(ridge),
            ridge_pair=rake(pair, ridge),
            blend=product(rate),
            blend_pair=rake(pair, rate),
            blend_wrong=rake(rotated, rate),
        )
    for key, p in settings.items():
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        assert not ((p @ BIT) * ~live).any()
        preds[key] = infer(p, pulse, True)
    for key in ("direct", "chain", "flat", "solo", "raw"):
        with np.load(old(s, key)) as f:
            np.testing.assert_array_equal(f["e"], t["e"][k])
            u = f["pred"].astype(float)
        preds["sumac_" + key] = dict(win=u[:, 0]) if key == "direct" else digest(u[:, :17], u[:, 17:28], u[:, 28])
    return preds


def proper(rows, d, s, r, p, sets):
    mask = np.arange(len(sets))
    boot = bootstrap(d, r)
    order = [
        ("product", "pair"),
        ("fixed", "interact"),
        ("wrong_pair", "interact"),
        ("count_only", "interact"),
        ("penalty", "interact"),
        ("bonus", "interact"),
    ]
    if s == "strict":
        order.extend([("fire", "blend_pair"), ("blend", "blend_pair"), ("blend_wrong", "blend_pair")])
    for ref, model in order:
        u, v = [-np.log(p[m]["subset"][mask, sets].clip(1e-7, 1)) for m in (ref, model)]
        rows.append(
            dict(
                split=s,
                scope="all",
                task="subset_nll",
                ref=ref,
                model=model,
                n=len(r),
                base=u.mean(),
                score=v.mean(),
                **boot(u - v),
            )
        )


def run(rows, d, data, s):
    t, k, loc, live, _, observed, delay = data
    r = t["r"][k]
    sets = target(t)[3][:, 0]
    y = {**observed, **joint(np.eye(16)[sets])}
    p = law(s, t, k, loc, live)
    proper(rows, d, s, r, p, sets)
    checks = [
        ("count_only", "interact"),
        ("penalty", "interact"),
        ("bonus", "interact"),
        ("product", "pair"),
        ("product", "group"),
        ("product", "pulse"),
        ("direct", "pulse"),
        ("pair", "pulse"),
        ("group", "pulse"),
        ("fixed", "interact"),
        ("wrong_pair", "interact"),
        ("raw", "pair_fixed"),
        ("sumac_raw", "pulse"),
        ("sumac_chain", "pulse"),
        ("sumac_solo", "pulse"),
        ("sumac_direct", "pulse"),
        ("sumac_flat", "pulse"),
    ]
    controls = [(key, "pulse") for key in TEST]
    tests = [
        ("fire", "blend"),
        ("pulse", "blend"),
        ("fire", "pulse"),
        ("touch", "pulse"),
        ("path", "pulse"),
        ("ridge", "ridge_pair"),
        ("blend", "blend_pair"),
        ("blend_wrong", "blend_pair"),
        ("fire", "blend_pair"),
        ("sumac_direct", "blend"),
        ("sumac_flat", "blend"),
    ]
    eligible = live.sum(1) > 1
    from cedarview16 import first

    ix = first(r, t["clock"][k], -k)
    masks = dict(
        all=np.arange(len(k)),
        first=ix,
        choice=np.flatnonzero(eligible),
        quiet=np.flatnonzero((~live | t["blind"][loc]).all(1)),
    )
    for name, ix in masks.items():
        boot = bootstrap(d, r[ix])
        pairs = checks.copy()
        if s == "strict":
            pairs += tests
            if name == "all":
                pairs += controls
        for goal in (
            "subset",
            "member",
            "multi",
            "link",
            "two",
            "identity",
            "opener",
            "ending",
            "trade",
            "down",
            "win",
        ):
            if name not in ("all", "first") and goal not in ("subset", "multi", "trade", "win"):
                continue
            costs = {
                key: np.square(v[goal][ix] - y[goal][ix]).reshape(len(ix), -1).sum(1)
                for key, v in p.items()
                if goal in v
            }
            for ref, model in pairs:
                if ref not in costs or model not in costs:
                    continue
                u, v = costs[ref], costs[model]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        ref=ref,
                        model=model,
                        n=len(ix),
                        base=u.mean(),
                        score=v.mean(),
                        **boot(u - v),
                    )
                )
    if s != "strict":
        return
    for key in ("pulse", "product", "pair", "direct", "blend", "blend_pair", "fire", "touch"):
        for task in ("link", "multi", "trade", "win"):
            prob = p[key][task]
            ece = abs(np.bincount((prob * 10).astype(int).clip(0, 9), prob - y[task])).sum() / len(k)
            rows.append(
                dict(
                    split=s,
                    scope="calibration",
                    model=key,
                    task=task,
                    n=len(k),
                    base=y[task].mean(),
                    score=prob.mean(),
                    ece=ece,
                )
            )
    # Sumac alerts use a hard-coded model list. Rename only within
    # the adapter, restoring the study's names in each saved result.
    mapping = dict(
        chain="pulse", raw="direct", solo="pair", flat="interact", merge="blend", stages="blend_pair", fire="fire"
    )
    group = []
    alerts(group, d, t, k, {key: p[val] for key, val in mapping.items()}, y, delay)
    for item in group:
        item["model"] = mapping[item["model"]]
        rows.append(item)
    for key in ("pulse", "blend", "fire", "interact", "blend_pair"):
        subset = p[key]["subset"]
        idx = np.flatnonzero(MANY)
        partner = idx[subset[:, MANY].argmax(1)]
        for cut in (0.1, 0.2):
            prob = p[key]["multi"]
            x = np.flatnonzero(prob >= cut)
            j = x[first(r[x], t["clock"][k[x]], prob[x])]
            hit = j[MANY[sets[j]]]
            exact = hit[partner[hit] == sets[hit]]
            rows.append(
                dict(
                    split=s,
                    scope="named",
                    task="multi",
                    model=key,
                    cut=cut,
                    n=len(j),
                    hits=len(hit),
                    exact=len(exact),
                    rate=len(hit) / len(j),
                    score=prob[j].mean(),
                    lead=np.median(delay["multi"][hit]) / 64,
                    half=(delay["link"][hit] > 32).sum(),
                    early=(delay["link"][exact] > 32).sum(),
                )
            )
    np.savez(OUT / "ebonyscore-local.npz", r=r, e=t["e"][k], **p["blend_pair"])


if __name__ == "__main__":
    data = source()
    d = development()[0]
    rows = []
    for s in SPLITS:
        run(rows, d, data, s)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ebonyscore.csv", index=False, float_format="%.9f")
