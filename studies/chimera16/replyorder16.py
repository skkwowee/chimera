"""Rank the next directed gun elimination after a hypothetical first one.

Development only. The 50 directed scores and 11 order coefficients
are compatible with volleyorder16.project. Retain its roles, legal links
and first-second interactions. Forecast all legal alternatives at cutoff.
Do not observe a death, its timing, or a future pose to issue a forecast.

Full transfers first-elimination scores estimated on each training fold
by triggerjoint16. Weight its four predicted time windows by .2,.6,1,1
since the second event usually needs time. Blend 40% of the resulting
log mass with 60% of the original unary score. Transfer strength and
discounts were explored on strict development folds, not independently
validated. Direct alternatives expand unary inputs and refit on second
events. The smaller sample motivates .35 feature scaling to strengthen
shrinkage on added terms. Reverse changes only projected movement, donor
cycles added terms across living teammates, peer_transfer instead cycles
the transferred signal. These proxies do not establish player perception.

Score only resolved training and test orders with two opposing firearm
deaths by five seconds. Trade means the second kill takes out the first
shooter. It need not be immediate. Disjoint means four distinct players.
Outcome-defined subsets explain gains and are never forecast filters.
Component rows split each role's link loss into changes to its probability
and identity conditional on that role, averaging both replacement orders.
Given_role rows assume the next role is known. Shift reassigns only the
update relative to the original first-kill predictions. Relative weights
the time bins by training second-to-first event density ratios. Half uses
an equal-weight blend with the undiscounted forecast.
Use equal weights per qualifying snapshot and resample series at fixed
predictions. Positive gain is a lower Brier score than the reference.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from triggerrank16 import fit
from volleyfirst16 import folds
from volleygrid16 import RUN, SAME, SECOND, TRADE, read
from volleyorder16 import ROLE, links, project, unary


def load():
    d = development()[0]
    t = read()
    r = t["r"]
    with np.load(OUT / "volleyorder-context-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        c = dict(f)
    n = len(load_forecasts()[0])
    return d, n, t, r, c


def cache(name, r, key):
    with np.load(OUT / f"{name}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        return f[key]


def sample(t):
    obs = np.flatnonzero((t["l"] >= 0) & ~t["alt"] & ~t["last"])
    k = t["k"][obs]
    y = SECOND[k] == t["l"][obs, None]
    assert (y.sum(1) == 1).all() and (k >= 0).all()
    return obs, k, y


def enrich(r, z):
    # The 25 unordered pairs expand to T-shoots and CT-shoots directed rows.
    pair = np.where(I < 5, 5 * I + J % 5, 5 * J + I % 5)
    sign = np.where(I < 5, 1.0, -1.0).astype("f")[None, :, None]

    def block(file, key, cols):
        return cache(file, r, key)[:, :, cols][:, pair]

    u = unary(z)
    # Deliberately reduce the dimension for the sparse second-event sample.
    path = block("triggerpath", "x", [1, 2, 3, 4, 7, 8])
    team = block("triggerteam", "x", [0, 2, 4, 5, 6, 11, 12, 13, 14, 15, 18, 19, 20, 21, 24, 25])
    cue = block("triggercue", "ray", [0, 4, 5, 8, 12, 13, 16, 20])
    mech = np.concatenate(
        [
            block("triggergrid", "timing", [0, 4, 5, 9, 13]),
            sign * block("reticleboard", "clock", [0, 3, 6]),
            sign * block("reticleboard", "spray", [0, 3, 5, 6]),
            sign * block("reticleboard", "fine", [0, 4, 6]),
            sign * block("reticleboard", "punch", [0, 1]),
        ],
        axis=2,
    )
    return u, dict(path=path, team=team, cue=cue, mech=mech)


def arrays(t, c, x):
    obs, k, y = sample(t)
    slots = SECOND[k]
    active = c["valid"][obs[:, None], slots]
    assert not (y & ~active).any()
    local = x[obs[:, None], slots]
    design = np.concatenate([local, ROLE[k], links(c, obs, k, False)], axis=2)
    return obs, k, y, active, design


def refit(t, c, x, groups):
    obs, k, y, v, mat = arrays(t, c, x)
    params = np.zeros((len(x), 61), "f")
    for tr, te in groups:
        keep = tr[obs]
        beta = fit(mat[keep], v[keep], y[keep].astype(float))
        params[te, :50] = x[te] @ beta[:-11]
        params[te, 50:] = beta[-11:]
    return params


DISCOUNT = np.array([0.2, 0.6, 1.0, 1.0])


def external(r, split):
    old = cache(f"volleyorder-{split}", r, "full")
    time = cache(f"triggerjoint-{split}", r, "time")
    signal = (time * DISCOUNT[None, :, None]).sum(1)
    return old, time, signal


def blend(old, signal, weight=0.4):
    # A row-wise normalization of signal would add the same constant
    # to all legal logits, so it cancels from the 40-choice softmax.
    par = old.copy()
    par[:, :50] = (1 - weight) * old[:, :50] + weight * np.log(signal.clip(min=1e-30))
    assert np.isfinite(par).all() and par.shape[1] == 61 and par.dtype == np.float32
    return par


def export(r, split, par):
    path = OUT / f"replyorder-{split}-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["r"], r)
            np.testing.assert_array_equal(f["full"], par)
    else:
        np.savez(path, r=r, full=par)


def variants(r, t, c, groups, old, signal):
    """Direct refits on second kills, with identical roles and interaction
    design. Separate movement and source assignment controls.
    """
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        z = {key: f[key] for key in ("state", "cue", "forward", "side")}
    u, blocks = enrich(r, z)
    pair = np.where(I < 5, 5 * I + J % 5, 5 * J + I % 5)
    back = cache("triggerpath", r, "back")[:, :, [1, 2, 3, 4, 7, 8]][:, pair]
    peer = c["peer"]
    alt = peer[:, I] * 5 + peer[:, J] % 5
    rows = np.arange(len(r))[:, None]
    assert c["valid"][rows, alt][c["valid"]].all()
    direct = {}
    for name in ("raw", "shrink", "reverse", "donor", "no_mech", "no_cue"):
        parts = blocks.copy()
        if name == "reverse":
            parts["path"] = back
        if name == "donor":
            parts = {key: v[rows, alt] for key, v in parts.items()}
        if name == "no_mech":
            del parts["mech"]
        if name == "no_cue":
            del parts["cue"]
        scale = 1.0 if name == "raw" else 0.35
        x = np.concatenate([u, *[scale * v for v in parts.values()]], axis=2)
        direct[name] = refit(t, c, x, groups)
        print(name, flush=True)
        del x
    direct["combined"] = blend(direct["shrink"], signal)
    direct["peer_transfer"] = blend(old, signal[rows, alt])
    return direct


def controls(r, split, old, time, signal):
    # Hold the role and interaction terms fixed. Replace only the
    # historical score for each directed candidate.
    orig = cache(f"volleyfirst-{split}", r, "full")[:, :50]
    pooled = cache(f"triggerjoint-{split}", r, "pooled")[:, :50]
    support = cache(f"reticledir-{split}", r, "full")[:, :50]
    reverse = 5 * J + I % 5

    def swap(p, q):
        mass = p + p[:, reverse]
        return mass * q / (q + q[:, reverse]).clip(min=1e-30)

    return dict(
        low=blend(old, signal, 0.2),
        high=blend(old, signal, 0.6),
        only=blend(old, signal, 1.0),
        initial=blend(old, orig),
        reticle=blend(old, support),
        pooled=blend(old, pooled),
        timed=blend(old, time.sum(1)),
        earlier=blend(old, (time * DISCOUNT[None, ::-1, None]).sum(1)),
        new_pair=blend(old, swap(signal, orig)),
        new_direction=blend(old, swap(orig, signal)),
    )


def withinrole(base, new, labels, k):
    """Substitute probability of a role or conditional link forecast
    within that role, keeping all three roles available in every case.
    Impossible roles are left at zero. This never selects the observed
    role as a model input.
    """
    same = SAME[k]
    trade = TRADE[k]
    disjoint = ~(same | trade)
    err = ((base - labels) ** 2).sum(1)
    end = ((new - labels) ** 2).sum(1)
    parts = {}
    for key, mask in dict(repeat=same, trade=trade, disjoint=disjoint).items():
        a = base * mask
        b = new * mask
        low = a.sum(1, keepdims=True)
        high = b.sum(1, keepdims=True)
        assert np.array_equal(low > 0, high > 0)
        change_mass = high * a / low.clip(min=1e-30)
        change_id = low * b / high.clip(min=1e-30)

        def cost(matrix, mask=mask):
            return ((matrix - labels * mask) ** 2).sum(1)

        parts[key + "_mass"] = 0.5 * (cost(a) - cost(change_mass) + cost(change_id) - cost(b))
        parts[key + "_identity"] = 0.5 * (cost(a) - cost(change_id) + cost(change_mass) - cost(b))
    np.testing.assert_allclose(sum(parts.values()), err - end, atol=1e-9)
    return parts


def attribution(frame, p, k, y):
    """Decompose the full link Brier over all observed two-kill sequences,
    then separately score the oracle that already knows the next role.
    The latter is a diagnostic only.
    """
    before = p["old"]
    after = p["full"]
    parts = withinrole(before, after, y, k)
    for key, change in parts.items():
        w = np.full(len(frame), 1 / len(frame))
        yield dict(
            split="strict",
            scope=key,
            task="component",
            model="full",
            ref="old",
            n=len(frame),
            gain=change.mean(),
            contribution=change.mean(),
            **compare(frame, change, w),
        )
    for key, mask in dict(repeat=SAME[k], trade=TRADE[k], disjoint=~(SAME[k] | TRADE[k])).items():
        use = (mask & y).any(1)
        fixed = frame.iloc[use]
        w = np.full(len(fixed), 1 / len(fixed))
        a = before[use] * mask[use]
        b = after[use] * mask[use]
        a /= a.sum(1, keepdims=True)
        b /= b.sum(1, keepdims=True)
        truth = y[use]
        old = ((a - truth) ** 2).sum(1)
        new = ((b - truth) ** 2).sum(1)
        effect = old - new
        yield dict(
            split="strict",
            scope=key,
            task="given_role",
            model="full",
            ref="old",
            n=len(w),
            base=old.mean(),
            brier=new.mean(),
            gain=effect.mean(),
            prior=(a.argmax(1) == truth.argmax(1)).sum(),
            top=(b.argmax(1) == truth.argmax(1)).sum(),
            **compare(fixed, effect, w),
        )


def alternatives(r, t, c, groups, old, time, signal):
    """Keep original first-kill prior; reassign only the relative update.
    Also try time weights based on training event histograms alone.
    """
    prior = cache("volleyfirst-strict", r, "full")[:, :50]
    peer = c["peer"]
    alt = peer[:, I] * 5 + peer[:, J] % 5
    ratio = signal / np.maximum(prior, 1e-30)
    switched = prior * ratio[np.arange(len(r))[:, None], alt]
    adjusted = np.zeros_like(signal)
    for a, b in groups:

        def counts(x, a=a):
            bucket = np.searchsorted([32, 64, 160, 321], x[a], side="right")
            hist = np.bincount(bucket, minlength=5)[:4] + 1
            return hist / hist.sum()

        weights = counts(t["time"]) / counts(t["lead"])
        adjusted[b] = (time[b] * weights[None, :, None]).sum(1)
    return dict(shift=blend(old, switched), relative=blend(old, adjusted), half=blend(old, time.sum(1), 0.5))


def evaluate(d, r, n, t, c, use, split, models):
    obs, k, y = sample(t)
    keep = use[obs]
    obs, k, y = obs[keep], k[keep], y[keep]
    p = {name: project(c, v, obs, k).astype(float) for name, v in models.items()}
    for q in p.values():
        np.testing.assert_allclose(q.sum(1), 1, atol=1.0e-6)
    scopes = dict(all=obs >= 0)
    same = SAME[k]
    trade = TRADE[k]
    disjoint = ~(same | trade)
    run = RUN[k]
    repeat = (y & same).any(1)
    returned = (y & trade).any(1)
    separate = (y & disjoint).any(1)
    gap = t["time"][obs] - t["lead"][obs]
    assert (repeat.astype(int) + returned + separate == 1).all()
    if split == "strict":
        yield from attribution(d.iloc[r[obs]], p, k, y)
        scopes.update(
            core=r[obs] < n,
            extra=r[obs] >= n,
            short=gap <= 32,
            long=gap > 32,
            late=t["time"][obs] >= 192,
            repeat=repeat,
            returning=returned,
            disjoint=separate,
        )
    for label, mask in scopes.items():
        frame = d.iloc[r[obs[mask]]]
        weight = np.full(len(frame), 1 / len(frame))
        role = dict(link=None)
        if label == "all":
            role.update(repeat=same, trade=trade, run=run, disjoint=disjoint)
        for task, flag in role.items():

            def cost(probs, y=y, flag=flag):
                err = probs - y
                return (err**2).sum(1) if flag is None else (err * flag).sum(1) ** 2

            targets = tuple(p)
            pairs = [("full", "old")]
            if split == "strict" and label == "all" and task == "link":
                pairs.extend((m, "old") for m in targets if m not in ("full", "old"))
                pairs.extend(
                    ("full", m)
                    for m in (
                        "shrink",
                        "initial",
                        "pooled",
                        "timed",
                        "earlier",
                        "new_pair",
                        "new_direction",
                        "peer_transfer",
                        "shift",
                        "relative",
                        "half",
                    )
                )
                pairs.extend(("shrink", m) for m in ("reverse", "donor", "no_mech", "no_cue"))
            for name, ref in pairs:
                a, b = p[name], p[ref]
                current, base = cost(a)[mask], cost(b)[mask]
                gain = base - current
                metrics = {}
                if flag is None:
                    metrics.update(
                        top=(a[mask].argmax(1) == y[mask].argmax(1)).sum(),
                        prior=(b[mask].argmax(1) == y[mask].argmax(1)).sum(),
                        changed=(a[mask].argmax(1) != b[mask].argmax(1)).sum(),
                    )
                else:
                    metrics.update(rate=(y[mask] * flag[mask]).sum(1).mean(), mean=(a[mask] * flag[mask]).sum(1).mean())
                yield dict(
                    split=split,
                    scope=label,
                    task=task,
                    model=name,
                    ref=ref,
                    n=len(frame),
                    base=base.mean(),
                    brier=current.mean(),
                    gain=gain.mean(),
                    contribution=gain.sum() / len(obs),
                    **metrics,
                    **compare(frame, gain, weight),
                )


def main():
    d, n, t, r, c = load()
    rows = []
    for split in ("maps", "teams", "extra", "strict"):
        use, groups = folds(d, r, n, split)
        old, time, signal = external(r[use], split)
        full = blend(old, signal)
        export(r[use], split, full)
        active = {k: v[use] for k, v in c.items()}
        subset = {k: v[use] for k, v in t.items()}
        models = dict(old=old, full=full)
        if split == "strict":
            models.update(alternatives(r, t, c, groups, old, time, signal))
            models.update(controls(r, split, old, time, signal))
            models.update(variants(r, t, c, groups, old, signal))
        rows.extend(evaluate(d, r[use], n, subset, active, np.ones(use.sum(), bool), split, models))
        print(split, flush=True)
    report = pd.DataFrame(rows)
    report.round(9).to_csv(OUT / "replyorder.csv", index=False)
    print(
        report.query("scope=='all' and task=='link'")[
            ["split", "model", "ref", "brier", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
