"""Does a direct contact model explain the open-line gain?

Development only. Keep every regular snapshot and braidblend's outer
folds. Current geometry supplies four static rays toward each live
opponent. Potential sight additionally requires the scoped or ordinary
view cone, no estimated smoke and no positive estimated flash time.
These are spectator approximations. They do not establish perception,
knowledge, intent, or that damage can actually be dealt.

Refit the original phase-specific wide logistic on training rows. Add
a shared penalized logistic correction on exposed training rows, using
the training logits as offsets. This directly regresses wins on signed
contact features, with no predicted losses, teacher or held residuals.
Also refit all coefficients together within phase with contact inputs
zero on hidden clocks. In the matched branch model use exactly the same
inputs plus observed training deaths, then integrate over all 1,024
loss vectors predicted at cutoff. Use the pressure trajectory preplant
and linked count distribution postplant as in braidblend. No branch is
selected by a held outcome.

Report both separately weighted ray subsets and gates evaluated across
all clocks at the original weights. Frozen candidate half-logit shifts
leave endpoints intact. Bootstrap with fixed held predictions. Exploratory:
the current-ray gate was chosen from previous development results.
"""

import argparse

import numpy as np
import pandas as pd
from braidblend16 import path
from braidwin16 import design, update
from commitjoint16 import fitlog
from competition16 import degrees
from costhurt16 import family
from gapfresh16 import rotate
from gaplift16 import references
from history16 import DEST, OUT, development, load_forecasts
from order16 import weights
from pressmatch16 import compare
from scipy.optimize import minimize
from scipy.special import expit
from strandcount16 import data
from strandfit16 import SPLITS, bank
from strandgrid16 import grid, targets
from strandmerge16 import calibrate
from strandvalue16 import actors, surface
from strandvalue16 import path as baseline
from volleyfirst16 import folds
from weavefit16 import distribution
from weavegrid16 import CELL, SETS


def contact(g):
    # All calculations below use histories through the pause only.
    live = g["live"]
    n = len(live)
    r = np.flatnonzero(~g["hidden"])
    x = development()[1][r, -2:]
    h = x[:, -1]
    teams = np.arange(10) // 5
    foe = (teams[:, None] != teams) & live[r, :, None] & live[r, None]
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1] & foe[:, :, :, None]
    line = rays.any(-1)
    assert line.any((1, 2)).all()
    with np.load(OUT / "pastview-local.npz") as f:
        smoke = f["smoke"][r, -1]
        cone = f["view"][r, -1]
        flash = f["flash"][r, -1] > 0
        expected = f["possible"][r, -1] & foe
        prior = f["possible"][r, -3:-1].any(1) & foe
    seen = line & cone & ~smoke & ~flash[:, :, None]
    np.testing.assert_array_equal(seen, expected)
    np.testing.assert_array_equal(seen.any((1, 2)), g["aim"][r, :, 1].any(1))
    gun = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    recent = np.load(OUT / "fireclock-local.npz")["counts"][r, -1] > 0
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -1].astype(bool)
    hp = h[:, :, 5] / 100
    price = h[:, :, 7] / 5000
    close = g["state"][r, :, 17]
    loaded = (gun[..., 0] >= 4) & (gun[..., 1] > 0) & (gun[..., 2] == 0)
    scoped_type = gun[..., 0] == 4
    rank = (1 + 0.5 * (1 - hp))[:, None]
    pos = h[:, :, :3]
    dist = np.linalg.norm(pos[:, None] - pos[:, :, None], axis=-1)
    target = np.degrees(np.arctan2(14, dist)).clip(0.9, 11)
    angle = degrees(h)
    old = degrees(x[:, 0])
    base = np.exp(-angle / 20)
    fine = np.exp(-angle / (1 + target))
    ready = 0.15 + 0.85 * loaded[:, :, None]
    hit = (0.12 + 0.40 * base + 0.48 * fine) * ready
    rayweight = 0.5 + 0.5 * rays.mean(3)
    simple = hit * rayweight
    visible = simple * seen
    incoming = visible.transpose(0, 2, 1)
    safe = visible * (1 - incoming)

    def gap(v):
        return v[:, :5].sum(1) - v[:, 5:].sum(1)

    def net(u):
        # Each potential victim contributes its strongest incoming line.
        return -gap(u.max(1))

    def peak(u):
        return u[:, :5].max((1, 2)) - u[:, 5:].max((1, 2))

    def score(u):
        return np.c_[net(u * rank), peak(u), gap(u.max(2))]

    other = rotate(live[r])
    row = np.arange(len(r))[:, None]
    false = h.copy()
    false[:, :, 3:5] = h[row, other, 3:5]
    alternative = degrees(false)
    alt = rayweight * ready * (0.12 + 0.40 * np.exp(-alternative / 20) + 0.48 * np.exp(-alternative / (1 + target)))
    altview = (alternative < 52) & ~smoke & ~flash[:, :, None] & line
    same = (angle < 52) & ~smoke & ~flash[:, :, None] & line
    escort = visible.sum(1) - visible.max(1)
    simple_score = score(visible)
    advantage = net(visible * rank)
    common = np.c_[
        simple_score,
        net(visible),
        net(safe),
        net(hit * seen),
        net(visible * recent[:, :, None]),
        net(visible * damage),
        net(visible * (price[:, None] - 0.7)),
        net(visible * (1 - hp[:, None])),
        net(visible * scoped_type[:, :, None]),
        net(visible * flash[:, None]),
        net(visible * (~loaded[:, None])),
        net(visible * prior),
        net(visible * ~prior.transpose(0, 2, 1)),
        net(visible * (base - np.exp(-old / 20))),
        net(visible * (1 - incoming) * rayweight),
        net(visible * close[:, None]),
        gap(visible.max(2) - incoming.max(2)),
        -gap(escort),
        net(seen * ready * base),
        net(seen * ready * fine),
        net(seen * ready * rayweight),
        net(visible * (dist < 500)),
        net(line * simple * ~smoke),
        net(line * simple * ~cone * ~smoke),
        advantage * g["post"][r],
        advantage * 5 / live[r].sum(1),
    ]
    # A narrower contact representation. Head and torso rays can
    # disagree, particularly near the lip of cover. Angular tolerance
    # accounts for target distance. These are cues, no hit is assumed.
    eye = pos.copy()
    eye[:, :, 2] += 64 - 18 * h[:, :, 11]
    dy = eye[:, None] - eye[:, :, None]
    yaw, pitch = np.deg2rad(h[:, :, 3:5]).transpose(2, 0, 1)
    forward = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    cosine = (forward[:, :, None] * dy).sum(3) / np.linalg.norm(dy, axis=3).clip(min=1)
    head = np.degrees(np.arccos(cosine.clip(-1, 1)))
    top = rays[:, :, :, 1] * np.exp(-head / (0.75 + 0.4 * target))
    body = rays[:, :, :, 0] * np.exp(-angle / (1 + target))
    shape = np.maximum(top, body)
    # The preplant archive contains weapon and armor as of the pause.
    # Postplant only the held weapon class is available here.
    weapons = np.zeros(loaded.shape, int)
    helmet = np.zeros(loaded.shape, bool)
    with np.load(OUT / "costhurt-local.npz") as f:
        pre = np.flatnonzero(~g["post"])
        np.testing.assert_array_equal(pre, f["r"])
        take = ~g["post"][r]
        j = np.searchsorted(pre, r[take])
        weapons[take] = family(f["held"][j])
        helmet[take] = f["helmet"][j]
    capable = np.isin(weapons, [1, 3, 4, 5])
    premium = np.isin(weapons, [1, 3])
    active = (0.75 + 0.25 * capable)[:, :, None] * ready
    opening = active * seen * (0.08 + 0.39 * base + 0.53 * shape)
    exposed = opening * (1 - opening.transpose(0, 2, 1))
    support = opening.sum(1) - opening.max(1)
    isolation = 1 - g["state"][r, :, 22]
    value = (0.8 + 0.2 * price + 0.5 * (1 - hp) + 0.2 * isolation)[:, None]
    urgency = 1 + 2 / live[r].sum(1)
    threat = exposed * value
    index = net(threat) * urgency
    shot_angle = top * seen * active
    close_range = np.exp(-dist / 700)
    actor = (0.5 + 0.5 * hp)[:, :, None]
    trigger = np.c_[
        index,
        score(opening),
        net(body * seen * active),
        net(shot_angle),
        net(shot_angle * (premium[:, :, None] | ~helmet[:, None])),
        net(exposed * actor),
        net(opening * (1 - hp[:, None])),
        net(opening * (~loaded)[:, None]),
        net(opening * close_range),
        net(opening * prior),
        net(opening * damage),
        net(opening * recent[:, :, None]),
        -gap(support),
        net(exposed * isolation[:, None]),
        index * g["post"][r],
    ]
    group = dict(
        pose=score(line * simple),
        cone=score(line * cone * simple),
        no_flash=score(line * cone * simple * ~smoke),
        no_smoke=score(line * cone * simple * ~flash[:, :, None]),
        sight=simple_score,
        no_ready=score(seen * simple / ready),
        angle=score(simple * same),
        rotated=score(alt * altview),
        scalar=advantage[:, None],
        contact=common,
        trigger=trigger,
        head=index[:, None],
    )
    store = {}
    for key, v in group.items():
        f = np.zeros((n, v.shape[1]))
        f[r] = v
        assert np.isfinite(f).all()
        store[key] = f
    print(
        "open",
        len(r),
        "seen",
        seen.any((1, 2)).sum(),
        "smoke",
        (smoke & line).any((1, 2)).sum(),
        "flash",
        (line & flash[:, :, None]).any((1, 2)).sum(),
        flush=True,
    )
    return store


def offset(x, y, base, c):
    # L2 logistic with fixed offset and no free intercept. Whenever
    # the candidate features vanish, odds are exactly the original.
    def objective(beta):
        z = base + x @ beta
        val = np.logaddexp(0, z).sum() - y @ z + 0.5 * beta @ beta / c
        return val, x.T @ (expit(z) - y) + beta / c

    fit = minimize(
        objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options=dict(ftol=1e-12, gtol=1e-7, maxiter=150)
    )
    assert abs(fit.jac).max() < 1e-3, fit.message
    return fit.x


def run(d, z, g, feat, n, split):
    use, groups = folds(d, np.arange(len(d)), n, split)
    with np.load(path(split)) as f:
        np.testing.assert_array_equal(f["use"], use)
        wide, pressure = f["wide"], f["pressure"]
    r = np.flatnonzero(use & z["pre"])
    law = np.load(OUT / f"braidrate-{split}-pressure-local.npy", mmap_mode="r")
    with np.load(OUT / f"braidrate-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
    with np.load(baseline(split)) as f:
        held = f["held"]
    fit = bank(split)
    identity = actors(g)
    loss = targets() > 0
    y = z["win"].astype(float)
    ray = ~g["hidden"]
    extra = np.c_[feat["contact"], feat["trigger"]]
    strong = dict(z, line=np.c_[z["line"], extra], rich=np.c_[z["rich"], extra])
    out = {k: wide.copy() for k in feat}
    out.update(joint=wide.copy(), matched=wide.copy())
    seen = np.zeros(len(d), bool)
    for step, (tr, te) in enumerate(groups):
        assert not seen[te].any()
        seen[te] = True
        log = np.zeros(len(d))
        for pre in (True, False):
            m = z["pre"] == pre
            a, b = tr & m, te & m
            if not b.any() and not (a & ray).any():
                continue
            field = "line" if pre else "rich"
            x = z[field]
            direct = fitlog(x[a], y[a])
            take = (a | b) & ray
            log[take] = direct.decision_function(x[take])
            np.testing.assert_allclose(expit(log[b & ray]), wide[b & ray], atol=2e-8)
            if b.any():
                x = strong[field]
                out["joint"][b] = fitlog(x[a], y[a]).predict_proba(x[b])[:, 1]
                logits, price = surface(strong, identity, loss, a, b, pre, True)
                idx = np.flatnonzero(b)
                for start in range(0, len(idx), 384):
                    slab = slice(start, start + 384)
                    u = idx[slab]
                    if pre:
                        loc = np.searchsorted(r, u)
                        np.testing.assert_array_equal(r[loc], u)
                        prob = law[loc]
                    else:
                        raw = distribution(fit["joint"][u], fit["terms"][u], g["live"][u])
                        prob = calibrate(raw, held[u])
                    point = expit(logits[slab][:, CELL] + price[slab] @ SETS.T)
                    out["matched"][u] = (prob * point).sum(1)
        a, b = tr & ray, te & ray
        for k, x in feat.items():
            penalty = 0.04 if k in ("contact", "trigger") else 0.25
            beta = offset(x[a], y[a], log[a], penalty)
            out[k][b] = expit(log[b] + x[b] @ beta)
        if step % 20 == 0:
            print(split, step, seen.sum(), flush=True)
    np.testing.assert_array_equal(seen, use)
    out.update(wide=wide, pressure=pressure)
    for v in out.values():
        assert np.isfinite(v[use]).all() and np.all((v[use] > 0) & (v[use] < 1))
    return use, out


def score(d, g, use, out, split):
    ray = ~g["hidden"][use]
    sight = g["aim"][use, :, 1].any(1)
    post = g["post"][use]
    frame = d.iloc[use].reset_index(drop=True)
    y = frame.win.to_numpy()
    p = {k: v[use] for k, v in out.items()}
    for k in p:
        if k not in ("wide", "joint", "pressure", "matched"):
            np.testing.assert_allclose(p[k][~ray], p["wide"][~ray])
    rows = []
    masks = dict(ray=ray, all=ray | ~ray)
    if split == "strict":
        masks.update(sight=sight, blocked=ray & ~sight, pre_ray=ray & ~post, post_ray=ray & post)
    main = [("wide", k) for k in p if k != "wide"] + [
        ("pose", "sight"),
        ("no_smoke", "sight"),
        ("no_flash", "sight"),
        ("no_ready", "sight"),
        ("rotated", "angle"),
        ("sight", "trigger"),
        ("sight", "pressure"),
        ("contact", "pressure"),
        ("trigger", "pressure"),
        ("joint", "pressure"),
        ("joint", "matched"),
        ("pressure", "matched"),
    ]
    brief = [
        ("wide", "sight"),
        ("wide", "head"),
        ("wide", "trigger"),
        ("wide", "joint"),
        ("wide", "pressure"),
        ("joint", "pressure"),
        ("joint", "matched"),
    ]
    for scope, m in masks.items():
        if scope == "ray":
            pairs = main
        elif scope == "all":
            pairs = brief + [("pressure", "matched")]
        else:
            pairs = brief
        u = frame[m]
        w = weights(u)
        for ref, k in pairs:
            a, b = p[ref][m], p[k][m]
            if np.array_equal(a, b):
                continue
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    ref=ref,
                    model=k,
                    selected=m.sum(),
                    shift=w @ abs(b - a),
                    **compare(u, y[m], a, b, w),
                )
            )
    w = weights(frame)
    refs = dict(wide_gate=p["wide"])
    if split in ("teams", "maps"):
        refs.update(references(split, y, w))
    for scope, prior in refs.items():

        def shift(k, ref="wide", prior=prior):
            return np.where(ray, update(prior, p[k], p[ref]), prior)

        bank = dict(
            base=prior,
            sight=shift("sight"),
            head=shift("head"),
            trigger=shift("trigger"),
            joint=shift("joint"),
            pressure=shift("pressure"),
            matched=shift("matched"),
            residual=shift("pressure", "joint"),
            matched_residual=shift("matched", "joint"),
        )
        pairs = [("base", k) for k in bank if k != "base"] + [
            ("sight", "pressure"),
            ("joint", "pressure"),
            ("joint", "matched"),
        ]
        for ref, k in pairs:
            a, b = bank[ref], bank[k]
            assert np.array_equal(a[~ray], b[~ray])
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    ref=ref,
                    model=k,
                    selected=ray.sum(),
                    shift=w @ abs(b - a),
                    **compare(frame, y, a, b, w),
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    d, z = data()
    n = len(load_forecasts()[0])
    g = grid()
    z = design(g, z)
    feat = contact(g)
    rows = []
    for split in SPLITS:
        use, out = run(d, z, g, feat, n, split)
        rows.extend(score(d, g, use, out, split))
        df = pd.DataFrame(rows)
        pick = df.query("split==@split and scope=='ray' and ref in ['wide','joint']")
        print(
            pick[["model", "ref", "base", "brier", "gain", "series_low", "series_high"]]
            .round(7)
            .to_string(index=False),
            flush=True,
        )
    dest = "/tmp/ch16-ref-focalwin.csv" if args.reference else OUT / "focalwin.csv"
    df.to_csv(dest, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
