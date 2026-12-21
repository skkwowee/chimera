"""Can matched individual fights predict the direction of the 5v4?

Development only. At 32 ticks after the opening kill use 20 unordered
living pairs, five opening-side players against four opponents. Refit on
all four training landmarks as in exactchain16. Keep its held probability
of no decisive second death and its mass for involvement of the opener
vs a teammate. Inside each group, predict which pairing is involved and
who would prevail. The opponent-reversal logit has no intercept. No
future event chooses a held prediction. Later deaths and net changes are training
targets or evaluation labels only. Health, equipment and clip count are
from the landmark. AWP and rifle inventory proxies come from freeze end,
not the currently active weapon. Projected lines, smoke and flash values
are replay estimates, not perception.

The chain baseline is checked against cached exactchain16 probabilities.
Full replaces only conditional shooter direction. Uniform and rotated are
pairing controls there. Finish uses remaining opponents' potential support
plus each duelist's HP and gear to fit the 5-second payoff given a candidate
second kill. Resource uses only the latter. Survivor refers to the shooter
in this hypothetical kill, without any requirement of later survival.
Stale rewinds only the scenario shooter's HP and equipment to the opening
for payoff estimation, preserving the current role and pair estimates.
The clean subset has no net HP changes since opening. Hurt is its complement.
Suffix chain keeps incumbent role frequencies. Suffix full re-estimates
shooter direction. Shift reallocates to another opposing slot within role.
Swap rotates both sets of eligible slots. Independent uses the product of
within-role marginals. Signed variants retain the chain probability of
an unchanged lead and update only the gain-minus-loss moment. Retain
variants model compensation relative to the candidate second killer.
Direct variants integrate win forecasts without the margin intermediate.

Margin = Brier on lead lost, unchanged or extended by five seconds after
opening. Lead = squared error of the predicted signed moment. Direction
is conditional on a qualifying next death for scoring only. Win always
refers to the opening side. Gain is chain loss minus reported model loss.
Full_gain, backed, resources and survivor subtract respectively full,
signed_finish_chain, signed_resource_chain and signed_survivor_chain loss
from the reported model's loss. Intervals resample series with fitted
forecasts fixed. The two scored folds evaluate the same rounds. Results
are exploratory over many comparisons without multiplicity adjustment.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from exactrole16 import design as role_features
from exactrole16 import read
from exactvalue16 import inputs
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from popwin16 import fit
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def interactions(t):
    """Directed firearm hits in the same last 32 ticks as the actor counts."""
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    r, clock = t["r"], t["tick"] + t["age"]
    key, time, i, j, gun, kind, hp = log.T
    keep = (kind == 0) & (gun == 1) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    table = np.zeros((len(r), 10, 10), int)
    for age in np.unique(t["age"]):
        rows = np.flatnonzero(t["age"] == age)
        loc = pd.Index(r[rows]).get_indexer(key[keep])
        index = rows[loc]
        dt = clock[index] - time[keep]
        ok = (loc >= 0) & (dt >= 0) & (dt < 32)
        np.add.at(table, (index[ok], i[keep][ok], j[keep][ok]), 1)
    np.testing.assert_array_equal(table.sum(2), t["cues"][:, 0, :, 2])
    np.testing.assert_array_equal(table.sum(1), t["cues"][:, 0, :, 3])
    return table


def arrays(t):
    r, x, k, v = t["r"], t["now"], t["k"], t["v"]
    n = len(r)
    row = np.arange(n)[:, None]
    own = k[:, None] // 5 * 5 + np.arange(5)
    foe = v[:, None] // 5 * 5 + np.arange(5)
    own = np.c_[k, own[own != k[:, None]].reshape(n, 4)]
    foe = foe[foe != v[:, None]].reshape(n, 4)
    i, j = np.repeat(own, 4, axis=1), np.tile(foe, (1, 5))
    assert (x[row, i, 5] > 0).all() and (x[row, j, 5] > 0).all()
    live = x[..., 5] > 0
    peer = rotate(live)
    origin = np.flatnonzero(t["age"] == 0)[t["g"]]
    np.testing.assert_array_equal(r[origin], r)
    old = x[origin]
    theta = t["angle"]
    frozen = x.copy()
    frozen[..., 3:5] = old[..., 3:5]
    earlier = degrees(frozen)
    shifted = x.copy()
    shifted[..., 3:5] = x[row, peer, 3:5]
    wrong = degrees(shifted)
    gear = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0]
    hp, armor, money, clip, reload_flag = x[..., 5:10].transpose(2, 0, 1)
    ready = ((clip > 0) & (reload_flag == 0)).astype(float)
    flash = t["flash"].clip(0, 2)
    prior = np.log1p(t["cues"][:, 0])
    oldshot = np.log1p(t["cues"][:, 1, :, 0])
    delta = x[..., :3] - t["past"][..., :3]
    speed = np.linalg.norm(delta, axis=2).clip(max=65)
    vector = x[row, j, :3] - x[row, i, :3]
    gap = np.linalg.norm(vector, axis=2)
    near = np.exp(-gap / 700)
    path = np.zeros_like(t["wall"], bool)
    path[t["e"], t["i"], t["j"]] = t["options"][:, 0].any((1, 2))
    clear = t["wall"] & ~t["smoke"]
    count = interactions(t)

    def stack(*args):
        return np.stack(args, axis=2).astype(float)

    def role(a, b, sgn):
        los = clear[row, a, b]
        contact = count[row, a, b]
        reach = path[row, a, b] & ~t["wall"][row, a, b]
        close = sgn * (delta[row, a] * vector).sum(2) / gap.clip(1)
        awp = gear[row, a, 12]
        rifle = gear[row, a, 13:16].sum(2)
        resource = stack(
            a < 5,
            a == k[:, None],
            hp[row, a],
            armor[row, a],
            money[row, a],
            ready[row, a],
            flash[row, a],
            speed[row, a],
            x[row, a, 11],
            close,
            oldshot[row, a],
            *[prior[row, a, c] for c in range(4)],
        )
        loadout = stack(awp, rifle, awp * (1 - near), rifle * near, x[row, a, 10], np.log1p(clip[row, a].clip(min=0)))

        def aim(angle):
            tight = np.exp(-angle[row, a, b] / 14)
            return stack(tight, tight * near, tight * los, tight * ready[row, a] * los, tight * reach)

        damage = stack(np.log1p(contact), contact > 0, (contact > 0) * near)

        # Other living players' aim on the very same opponent. Exclude
        # this duelist before taking the strongest potential support.
        def cover(target):
            other = (
                (np.arange(10)[None, None, :] // 5 == a[:, :, None] // 5)
                & (np.arange(10) != a[:, :, None])
                & live[:, None, :]
            )
            angle = theta[row, :, target]
            los3 = clear[row, :, target]
            strongest = np.exp(-angle / 18) * other
            possible = strongest * los3 * ready[:, None, :]
            return stack(strongest.max(2), possible.max(2), (possible * prior[:, None, :, 0]).max(2))

        return dict(
            context=resource,
            weapon=loadout,
            damage=damage,
            live=aim(theta),
            past=aim(earlier),
            peer=aim(wrong),
            support=cover(b),
            other=cover(peer[row, b]),
        )

    f, g = role(i, j, 1), role(j, i, -1)
    block = {key: f[key] - g[key] for key in f}

    def join(*keys):
        return np.concatenate([block[key] for key in keys], axis=2)

    common = ("context", "weapon", "damage")
    forms = dict(
        state=join("context"),
        plain=join(*common),
        aim=join(*common, "live"),
        full=join(*common, "live", "support"),
        frozen=join(*common, "past", "support"),
        peer=join(*common, "peer", "support"),
        other=join(*common, "live", "other"),
        no_hit=join("context", "weapon", "live", "support"),
        no_weapon=join("context", "damage", "live", "support"),
    )
    line = clear[row, i, j] | clear[row, j, i]
    future = path[row, i, j] | path[row, j, i]
    angle = np.exp(-np.minimum(theta[row, i, j], theta[row, j, i]) / 16)
    # Symmetric pair selection cannot indicate which side wins the duel.
    selection = stack(
        near,
        line,
        line * near,
        angle,
        angle * near,
        angle * line,
        future & ~line,
        future * angle,
        near * (prior[row, i, 0] + prior[row, j, 0]),
        near * (prior[row, i, 1] + prior[row, j, 1]),
        np.log1p(count[row, i, j] + count[row, j, i]),
        near * (speed[row, i] + speed[row, j]),
    )
    first, second, lag = t["tags"].T
    plus = (i == first[:, None]) & (j == second[:, None])
    minus = (i == second[:, None]) & (j == first[:, None])
    observed = plus | minus
    np.testing.assert_array_equal(observed.sum(1), (lag > 0) & (lag <= 320))
    role = np.where(plus.any(1), 0, 2) + (observed.argmax(1) >= 4)
    role[~observed.any(1)] = 4

    def counterpressure(a, b):
        others = (
            (np.arange(10)[None, None, :] // 5 == b[:, :, None] // 5)
            & (np.arange(10) != b[:, :, None])
            & live[:, None, :]
        )
        proximity = np.exp(-np.linalg.norm(x[:, None, :, :3] - x[row, a, :3][:, :, None], axis=3) / 700)
        covered = clear[row, :, a]
        incoming = theta[row, :, a]
        aim = np.exp(-incoming / 18)
        threat = proximity * others
        aim_ready = aim * ready[:, None, :]

        def peak(z):
            return (z * threat).max(2)

        return stack(
            threat.max(2),
            peak(aim),
            peak(covered),
            peak(aim_ready * covered),
            peak(aim_ready * prior[:, None, :, 0]),
            hp[row, a],
            money[row, a],
            hp[row, b],
            money[row, b],
        )

    support = np.concatenate([counterpressure(i, j), counterpressure(j, i), np.zeros((n, 1, 9))], axis=1)
    start = np.concatenate([old[row, i][:, :, [5, 7]], old[row, j][:, :, [5, 7]], np.zeros((n, 1, 2))], axis=1)
    assert np.array_equal(start[t["age"] == 0], support[t["age"] == 0, :, 5:7])
    variants = dict(
        stale=start,
        counter=support[:, :, :5],
        finish=support,
        resource=support[:, :, 5:],
        victim=support[:, :, 7:],
        survivor=support[:, :, 5:7],
        hp=support[:, :, [5, 7]],
        gear=support[:, :, [6, 8]],
    )
    return forms, selection, observed, role, variants


def pairing(x, truth, a, b):
    """Conditional softmax within the four and sixteen possible pairs."""
    train = a & truth.any(1)
    response = truth[train]
    allowed = response[:, :4].any(1)[:, None] == (np.arange(20) < 4)
    chosen = x[train][allowed]
    mean, sd = chosen.mean(0), chosen.std(0).clip(0.05)
    design = ((x[train] - mean) / sd).clip(-5, 5)

    def objective(w):
        logit = np.where(allowed, design @ w, -np.inf)
        val = logsumexp(logit, axis=1).sum() - logit[response].sum() + 25 * w @ w
        grad = np.einsum("ij,ijk->k", softmax(logit, axis=1) - response, design) + 50 * w
        return val, grad

    opt = minimize(objective, np.zeros(len(sd)), jac=True, method="L-BFGS-B")
    assert opt.success, opt.message
    score = ((x[b] - mean) / sd).clip(-5, 5) @ opt.x
    return np.c_[softmax(score[:, :4], axis=1), softmax(score[:, 4:], axis=1)]


def direction(x, pair, role, a, b):
    """Shared signed actor contrast. Zero center preserves antisymmetry."""
    train = a & (role != 4)
    rows = np.flatnonzero(train)
    design = x[rows, pair[rows].argmax(1)]
    scale = np.sqrt((design**2).mean(0)).clip(0.05)
    model = LogisticRegression(C=0.005, fit_intercept=False, max_iter=200)
    model.fit((design / scale).clip(-5, 5), role[train] < 2)
    assert model.n_iter_.max() < 200
    score = (x[b] / scale).clip(-5, 5) @ model.coef_[0]
    return expit(score)


def transition(x, y, won, role, a, b):
    """Identical train-only role to margin to win transformation as exactchain16."""
    scaler = StandardScaler().fit(x[a])
    train, test = scaler.transform(x[a]), scaler.transform(x[b])
    win = fit(np.c_[train, 4 * (y[a] - 1)], won[a], 0.006)
    value = expit((test @ win.coef_[0, :-1] + win.intercept_[0])[:, None] + 4 * np.arange(-1, 2) * win.coef_[0, -1])
    opt = np.c_[np.eye(5) * 4, [5, 5, -5, -5, 0]]
    step = fit(np.c_[train, opt[role[a]]], y[a], 0.006)
    branch = np.stack([step.predict_proba(np.c_[test, np.tile(row, (len(test), 1))]) for row in opt], axis=1)
    return branch, value


def allocate(weight, p, prior):
    duel = weight * p
    q = np.c_[duel[:, :4].sum(1), duel[:, 4:].sum(1)]
    mass = prior[:, :2] + prior[:, 2:4]
    prob = np.c_[mass * q, mass * (1 - q), prior[:, 4]]
    np.testing.assert_allclose(prob.sum(1), 1)
    assert (prob >= -1.0e-10).all()
    return prob


def followup(base, variants, role, pair, y, a, b, weight, q, prior, won, null):
    """Predict net outcome after all 40 directed potential second kills.

    Integrate over the predicted pairing breakdown within each role.
    Hold the chain role frequencies fixed or replace their directions.
    Auxiliary variables represent candidate-specific counterpressure.
    The null alternative receives no candidate-specific features.
    """
    scaler = StandardScaler().fit(base[a])
    train, test = scaler.transform(base[a]), scaler.transform(base[b])
    opt = np.c_[np.eye(5) * 4, [5, 5, -5, -5, 0]]
    group = np.r_[np.arange(20) >= 4, (np.arange(20) >= 4) + 2, 4].astype(int)
    observed = np.where(role[a] == 4, 40, 20 * (role[a] >= 2) + pair[a].argmax(1))
    np.testing.assert_array_equal(group[observed], role[a])
    joint = np.c_[weight * q, weight * (1 - q), np.ones(b.sum())]
    cond = joint / (joint @ np.eye(5)[group])[:, group]
    new = allocate(weight, q, prior)

    def expected(prob, role_probs, rotated=False, control=None):
        allocation = cond.copy()
        if rotated:
            allocation[:, :40] = np.roll(allocation[:, :40].reshape(-1, 10, 4), 1, axis=2).reshape(-1, 40)
        if control:
            for begin, end in ((0, 4), (4, 20), (20, 24), (24, 40)):
                table = cond[:, begin:end].reshape(len(cond), -1, 4)
                if control == "swap":
                    target = np.roll(np.roll(table, 1, axis=1), 1, axis=2)
                elif control == "independent":
                    target = table.sum(2, keepdims=True) * table.sum(1, keepdims=True)
                else:
                    assert control == "uniform"
                    target = np.full_like(table, 1 / (end - begin))
                allocation[:, begin:end] = target.reshape(len(cond), -1)
        mass = role_probs[:, group] * allocation
        np.testing.assert_allclose(mass.sum(1), 1)
        return np.einsum("nc,ncj->nj", mass, prob)

    short_opt = np.c_[np.eye(5) * 2, [4, 4, -4, -4, 0]]
    width = train.shape[1]

    def direct(train_add, test_add):
        model = fit(np.c_[train, short_opt[role[a]], train_add], won[a], 0.006)
        const = (test @ model.coef_[0, :width] + model.intercept_[0])[:, None]
        event = (short_opt[group] @ model.coef_[0, width : width + 6])[None, :]
        return expit(const + event + test_add @ model.coef_[0, width + 6 :])[:, :, None]

    direct_base = direct(np.empty((len(train), 0)), np.empty((len(test), 41, 0)))
    yield "single", expected(direct_base, prior)
    for model, design in variants.items():
        actual = design[np.flatnonzero(a), observed]
        mu = actual[observed != 40].mean(0)
        sd = actual[observed != 40].std(0).clip(0.04)
        # Signed counterpressure, so a dangerous returner is unfavorable
        # when the opener side wins this hypothesized second kill.
        sign = np.repeat([1, -1, 0], [20, 20, 1])
        vtrain = ((actual - mu) / sd).clip(-4, 4) * sign[observed, None]
        vtest = ((design[b] - mu) / sd).clip(-4, 4) * sign[None, :, None]
        x = np.c_[train, opt[role[a]], vtrain]
        fitted = fit(x, y[a], 0.006)
        width = train.shape[1]
        common = test @ fitted.coef_[:, :width].T + fitted.intercept_
        specific = opt[group] @ fitted.coef_[:, width : width + 6].T
        prob = softmax(common[:, None, :] + specific[None, :, :] + vtest @ fitted.coef_[:, width + 6 :].T, axis=2)
        yield model + "_chain", expected(prob, prior)
        if model in ("resource", "finish", "survivor"):
            for control in ("swap", "independent", "uniform"):
                yield model + "_" + control, expected(prob, prior, control=control)
        if model in ("stale", "survivor", "hp", "gear"):
            continue
        yield model + "_full", expected(prob, new)
        yield model + "_shift", expected(prob, prior, True)
        prob_win = direct(vtrain, vtest)
        yield "direct_" + model, expected(prob_win, prior)
        yield "direct_" + model + "_shift", expected(prob_win, prior, True)

    # Re-express the net margin relative to whoever gets the next kill.
    # Sharing parameters across both directions pools the support signal.
    # In the held mixture all 40 candidate scenarios remain available.
    # Retain the incumbent output in the no-qualifying-next-kill branch.
    z = variants["finish"]
    use = observed < 40
    sign = np.repeat([1, -1, 0], [20, 20, 1])
    standardized = StandardScaler().fit(z[np.flatnonzero(a)[use], observed[use]])
    base_train = train[use] * sign[observed[use], None]
    context = np.c_[np.eye(4) * 2, [2, 2, -2, -2]]
    initial = np.c_[base_train, context[role[a][use]]]
    actual = standardized.transform(z[np.flatnonzero(a)[use], observed[use]]).clip(-4, 4)
    rel = 1 + sign[observed[use]] * (y[a][use] - 1)
    hypothetical = standardized.transform(z[b, :40].reshape(-1, z.shape[-1])).clip(-4, 4).reshape(b.sum(), 40, -1)
    for name, cols in (("retain_base", 0), ("retain_cover", 5), ("retain", 9)):
        model = fit(np.c_[initial, actual[:, :cols]], rel, 0.006)
        raw = (test @ model.coef_[:, :width].T)[:, None, :] * sign[None, :40, None]
        raw += context[group[:40]] @ model.coef_[:, width : width + 5].T + model.intercept_
        raw += hypothetical[:, :, :cols] @ model.coef_[:, width + 5 :].T
        prob = softmax(raw, axis=2)
        prob[:, 20:] = prob[:, 20:, ::-1].copy()
        scenarios = np.concatenate([prob, null[:, None, :]], axis=1)
        yield name, expected(scenarios, prior)
        if cols == 9:
            yield "retain_full", expected(scenarios, new)
            yield "retain_shift", expected(scenarios, prior, True)


def forecast(d, n, t, forms, s, pair, role, features, y, won, split):
    r, age = t["r"], t["age"]
    m = (r >= n) == (split == "extra")
    selected = m & (age == 32)
    with np.load(OUT / f"exactrole-{split}-local.npz") as z:
        np.testing.assert_array_equal(np.array([r[m], age[m]]), [z["r"], z["age"]])
        np.testing.assert_array_equal(role[m], z["truth"][:, :, 1].argmax(1))
        prior = np.zeros((len(r), 5))
        prior[m] = z["full"][:, :, 1]
    with np.load(OUT / f"exactchain-{split}-local.npz") as z:
        np.testing.assert_array_equal([r[m], age[m], t["tick"][m]], [z["r"], z["age"], z["tick"]])
        np.testing.assert_array_equal(y[m], np.sign(z["net"]) + 1)
        half = z["age"] == 32
        single = z["win_single5"][half]
        cached = z["base_5_full"][half], z["win_base_5_full"][half]
    predictions = {}
    final = {}
    direct = {}
    forms, variants = forms
    check = np.zeros(len(r), int)
    margins = np.zeros((len(r), 5, 3))
    values = np.zeros((len(r), 3))
    for a, b in sets(d, n, r, split):
        b = b & (age == 32)
        if not b.any():
            continue
        check[b] += 1
        assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
        margins[b], values[b] = transition(features, y, won, role, a, b)
        weight = pairing(s, pair, a, b)
        fixed = prior[b]
        proposals = {"chain": fixed}
        for name, x in forms.items():
            q = direction(x, pair, role, a, b)
            proposals[name] = allocate(weight, q, fixed)
            if name == "full":
                uniform = np.broadcast_to(np.where(np.arange(20) < 4, 0.25, 1 / 16), weight.shape)
                permuted = np.roll(weight.reshape(len(weight), 5, 4), 1, axis=2).reshape(len(weight), 20)
                proposals["uniform"] = allocate(uniform, q, fixed)
                proposals["rotated"] = allocate(permuted, q, fixed)
                proposals["blend"] = (proposals["full"] + fixed) / 2
                for key, margin in followup(
                    features, variants, role, pair, y, a, b, weight, q, fixed, won, margins[b, 4]
                ):
                    if margin.shape[1] == 1:
                        direct.setdefault(key, np.zeros((len(r), 1)))[b] = margin
                    else:
                        final.setdefault(key, np.zeros((len(r), 3)))[b] = margin
        for name, p in proposals.items():
            predictions.setdefault(name, np.zeros((len(r), 5)))[b] = p
    np.testing.assert_array_equal(check, selected)
    output = {}
    for name, forecast in predictions.items():
        p = forecast[selected]
        margin = np.einsum("ni,nij->nj", p, margins[selected])
        win = (margin * values[selected]).sum(1)
        out = dict(
            margin=margin,
            win=win[:, None],
            lead=(margin[:, 2] - margin[:, 0])[:, None],
            role=p,
            direction=p[:, :2].sum(1, keepdims=True) / (1 - p[:, 4:]),
        )
        output[name] = out
    np.testing.assert_allclose(output["chain"]["margin"], cached[0], atol=1.0e-8)
    np.testing.assert_allclose(output["chain"]["win"].ravel(), cached[1], atol=1.0e-8)
    for key, margin in final.items():
        p = margin[selected]
        output[key] = dict(
            margin=p, win=(p * values[selected]).sum(1, keepdims=True), lead=(p[:, 2] - p[:, 0])[:, None]
        )
    # Constrain the revised directional moment to the chain's existing
    # forecast of how often the lead changes in either direction.
    change = 1 - output["chain"]["margin"][:, 1]
    for source in (
        "finish_chain",
        "finish_shift",
        "retain",
        "full",
        "retain_full",
        "counter_chain",
        "resource_chain",
        "victim_chain",
        "survivor_chain",
        "hp_chain",
        "gear_chain",
        "survivor_uniform",
        "survivor_swap",
        "stale_chain",
        "resource_uniform",
        "resource_swap",
        "resource_independent",
        "finish_independent",
        "finish_swap",
        "finish_uniform",
    ):
        edge = output[source]["lead"][:, 0].clip(-change, change)
        p = np.c_[(change - edge) / 2, 1 - change, (change + edge) / 2]
        output["signed_" + source] = dict(
            margin=p, lead=edge[:, None], win=(p * values[selected]).sum(1, keepdims=True)
        )
    for key, p in direct.items():
        output[key] = dict(win=p[selected])
    np.testing.assert_allclose(output["single"]["win"].ravel(), single, atol=1.0e-8)
    return selected, output


def evaluate(d, n, t, forms, s, pair, role, features, y, won, split):
    selected, output = forecast(d, n, t, forms, s, pair, role, features, y, won, split)
    r = t["r"][selected]
    truth = dict(
        margin=np.eye(3)[y[selected]],
        lead=(y[selected] - 1)[:, None],
        win=won[selected, None],
        role=np.eye(5)[role[selected]],
        direction=(role[selected] < 2)[:, None],
    )
    now = t["now"][selected]
    origin = np.flatnonzero(t["age"] == 0)[t["g"][selected]]
    unchanged = (now[..., 5] == t["now"][origin, :, 5]).all(1)
    for task, target in truth.items():
        keep = (role[selected] < 4) if task == "direction" else np.ones(len(r), bool)
        for scope, ix in (("all", keep), ("clean", keep & unchanged), ("hurt", keep & ~unchanged)):
            if scope != "all" and task not in ("margin", "win"):
                continue
            diff = setup(d, r[ix])
            loss = {key: np.square(p[task][ix] - target[ix]).sum(1) for key, p in output.items() if task in p}
            for key, l in loss.items():
                if task in ("role", "direction", "lead") and key not in (
                    "chain",
                    "full",
                    "uniform",
                    "rotated",
                    "frozen",
                    "peer",
                    "other",
                    "blend",
                    "finish_chain",
                    "retain",
                    "retain_full",
                    "signed_survivor_chain",
                ):
                    continue
                if scope != "all" and key not in (
                    "full",
                    "no_hit",
                    "chain",
                    "signed_survivor_chain",
                    "signed_stale_chain",
                    "signed_survivor_swap",
                ):
                    continue
                comp = diff(l - loss["full"])
                matched = {}
                if key in (
                    "signed_resource_uniform",
                    "signed_resource_swap",
                    "signed_resource_independent",
                    "signed_victim_chain",
                    "signed_survivor_chain",
                    "signed_gear_chain",
                    "signed_hp_chain",
                ):
                    delta = diff(l - loss["signed_resource_chain"])
                    matched = dict(resources=delta["gain"], resources_low=delta["low"], resources_high=delta["high"])
                if key in ("signed_survivor_swap", "signed_survivor_uniform", "signed_stale_chain"):
                    delta = diff(l - loss["signed_survivor_chain"])
                    matched = dict(survivor=delta["gain"], survivor_low=delta["low"], survivor_high=delta["high"])
                if key.startswith("signed_finish_") and key != "signed_finish_chain":
                    delta = diff(l - loss["signed_finish_chain"])
                    matched = dict(backed=delta["gain"], backed_low=delta["low"], backed_high=delta["high"])
                p = output[key][task][ix]
                yield dict(
                    split=split,
                    task=task,
                    scope=scope,
                    model=key,
                    n=ix.sum(),
                    brier=l.mean(),
                    **diff(loss["chain"] - l),
                    full_gain=comp["gain"],
                    full_low=comp["low"],
                    full_high=comp["high"],
                    truth=target[ix, -1].mean(),
                    mean=p[:, -1].mean(),
                    **matched,
                )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    k = t["k"]
    won = (d.win.to_numpy(int)[t["r"]] == (k < 5)).astype(int)
    dead = t["dying"] <= 320
    y = np.sign((dead * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1)) + 1
    features = inputs(d, t, role_features(t)[0])["base"]
    forms, s, pair, role, variants = arrays(t)
    forms = forms, variants
    rows = []
    for split in ("maps", "teams", "extra"):
        rows.extend(evaluate(d, n, t, forms, s, pair, role, features, y, won, split))
        print(split, flush=True)
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactduel.csv", index=False)
    print(
        report.query(
            "scope=='all' and task in ['margin','win'] "
            "and model in ['chain','full','signed_survivor_chain','signed_survivor_swap']"
        )[["split", "task", "model", "brier", "gain", "low", "high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
