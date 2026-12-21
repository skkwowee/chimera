"""Kauri. Why is strict Sumac Average so far from a direct stock logit?

Development-only retrospective audit. All stages are frozen T-win
predictions on precisely the same preplant clocks. They are not training
data here. Clock and review use their respective policies and weights.
Jarrah Simple Direct and Iroko Stock are fixed across policies. Strict
outer folds exclude teams, event and current map. Every series interval
conditions on the predictions. They overlap the extensive development
search and cannot establish transfer to fresh demos.

Check ordering, horizons and refit identities.
Recompute both final Sumac history tilts from events in the archived folds.
Check that deleting damage, fire and step summaries from rounds 1+, 7+,
13+, 18+ or 25+ leaves both raw history terms unchanged through each
cutoff. This tests only the event summaries used by these terms.
Recompute Rowan's
first history adjustment by accumulating completed rounds. Reconstruct
the final Sumac averaging/calibration stream one pause at a time. Verify
the archived start and flow contributions at intermediate layers. These
checks do not audit every upstream model or initial feature extraction.
The start column telescopes observed changes by subtracting the same
stage with its history update replaced by the stage input. This is
bookkeeping with subsequent inputs held fixed, not a retraining ablation.
For Juniper, attribution includes the interaction with soft rescaling and
centering. For Sumac count the lag/current mean before the final stream
rule. Other captures route effects, residual changes and calibration.
The Brier attribution uses the symmetric endpoint gradient and adds
exactly across the two channels. Entry uses the first observed eligible
pause. After_loss picks the first measured depleted roster. Reset means
round 1 in each demo, not a reset of all shared information. Quiet
requires no estimated sight, no recent live-player shot and no recent
gun HP. None of these probes conditions on a later casualty.

The simulation is a diagnostic for selection, not a forecast. No true
outcome direction is used to select new features. Reverse residual
directions independently by whole series, with no change in magnitude.
Even synthetic, noisy histories can appear useful on a reused panel.
The random signs are independent of the frozen data. Sign reversals
of binary residuals are not new binary outcomes. These are sensitivity
scales, not p-values or a reconstruction of the actual searches.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from aldernet16 import folds
from birchflow16 import load
from history16 import OUT, development
from larchearly16 import LINK, WIN
from order16 import weights
from sumacbuy16 import evaluate
from sumaccal16 import stream


def panel():
    d, h = development()[:2]
    with np.load(OUT / "irokobank-local.npz") as f:
        r = f["r"]
        seen = f["state"][..., 9].any((1, 2))
        live = f["live"]
        action = f["action"]
    shot = (action[..., [0, 4]].sum(2) * live).sum(1) > 0
    recent = action[..., [2, 3, 6, 7]].sum((1, 2)) > 0
    quiet = ~(seen | shot | recent)
    np.testing.assert_array_equal(live, h[r, -1, :, 5] > 0)
    assert not h[r, -1, :, 13].any() and len(np.unique(r)) == len(r) == 24968
    train, test = folds(d, r, "strict")
    with np.load(OUT / "oakgrid-local.npz") as f:
        for key, m in (("r", r), ("strict_train", train), ("strict_test", test)):
            np.testing.assert_array_equal(f[key], m)
    f = d.iloc[r].reset_index(drop=True)
    g = stream(f, live)
    assert (g["start"] <= np.arange(len(r))).all()
    assert (g["lo"] <= g["start"]).all()
    # Independently replay the first adaptation including side switches.
    with np.load(OUT / "rowanstart-strict-factors-local.npz") as raw:
        np.testing.assert_array_equal(r, raw["r"])
        risk = raw["base"][:, :, 2]
    with np.load(OUT / "oakgrid-local.npz") as raw:
        dead = raw["aux"][:, :, 1].astype(float)
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    cheap = (h[r, -1, :, 7] < 3000) & live
    correction = np.zeros(len(r))
    for loc in f.groupby(["series", "demo"]).indices.values():
        blocks = f.iloc[loc].groupby("round", sort=True).indices
        numer = 0.0
        denom = 20.0
        for local in blocks.values():
            ids = loc[local]
            correction[ids] = 0.1 * numer / denom
            numer += (cheap[ids] * (risk[ids] - dead[ids]) * sign).sum()
            denom += (cheap[ids] * risk[ids] * (1 - risk[ids])).sum()
    return r, f, g, live, quiet, correction


def final_stream(f, g, live, mean, simple, low, high):
    """No later positions, aggregate labels or final round lengths."""
    out = np.empty(len(f))
    times = f.seconds.to_numpy()
    for k, group in enumerate(g["group"]):
        if k == 0 or g["group"][k - 1] != group:
            first = k
            reset = k
        elif not np.array_equal(live[k], live[k - 1]):
            reset = k
        a = 0.30 + 0.15 * np.tanh((20 - times[k] + times[reset]) / 10)
        b = 0.15 + 0.10 * np.tanh((times[k] - 45) / 30)
        p = mean[k]
        update = (
            a * (mean[reset] - p)
            + b * (mean[first] - 0.5)
            + 0.015 * (not live[k].all())
            + 0.25 * (p - simple[k])
            + 0.015 * (p - 0.5)
        )
        out[k] = np.clip(p + 4 * p * (1 - p) * update, low[k], high[k])
    return out


def chain(r, f, g, live, correction, policy):
    def get(tag, key):
        return load(f"{tag}-strict-{policy}", r, key)[0]

    def stage(tag, key):
        return get(tag + "blend", key)

    def check(x, y):
        np.testing.assert_allclose(x, y, atol=1.0e-7, rtol=0)

    flow = get("yarnflow", "relay_none") @ LINK
    low, high = flow[:, 3], 1 - flow[:, 2]

    def clip(p):
        return np.clip(p, low, high)

    bank = dict(
        stock=load("irokostock-strict", r, "stock")[0],
        direct=load("jarrahvalue-strict", r, "simple_direct")[0],
        umber=get("umberjoint", "blend") @ WIN,
        wake=get("wakeflow", "watch") @ WIN,
        yarn=get("yarnflow", "relay_short") @ WIN,
        zephyr=stage("zephyr", "double"),
        birch=stage("birch", "both"),
        cedar=stage("cedar", "both"),
        aspen=get("aspenflow", "travel"),
        credit=stage("rowan", "credit"),
    )
    updates = {}
    p = bank["credit"]
    check(correction, get("rowanstart", "offset"))
    bank["online"] = stage("rowan", "online")
    check(clip(p + correction), bank["online"])
    updates["online"] = bank["online"] - p
    p = bank["online"]
    check(p, stage("linden", "online"))
    market = get("lindenflow", "light")
    bank["linden"] = stage("linden", "narrow")
    check(bank["linden"], clip(get("lindenstart", "score_narrow") + market - p))
    updates["linden"] = bank["linden"] - clip(market)
    p = bank["linden"]

    def soft(a):
        u = clip(p + 4 * p * (1 - p) * (a - p))
        return clip(u + 4 * u * (1 - u) * 0.01)

    wide = stage("juniper", "wide")
    bank["juniper"] = stage("juniper", "soft_center")
    check(bank["juniper"], soft(clip(stage("juniper", "pulse") + wide - p)))
    updates["juniper"] = bank["juniper"] - soft(wide)
    p = bank["juniper"]
    bank["maple"] = stage("maple", "both")
    route = stage("maple", "route")
    check(bank["maple"], clip(route + stage("maple", "recency") - p))
    updates["maple"] = bank["maple"] - clip(route)
    p = bank["maple"]

    def align(q):
        return clip(q - 0.04 * q * (1 - q))

    bank["spruce"] = stage("spruce", "center")
    pulse = stage("spruce", "normalized")
    check(bank["spruce"], align(clip(stage("spruce", "linear") + pulse - p)))
    updates["spruce"] = bank["spruce"] - align(pulse)
    for tag, ref, key, term in (("beech", "spruce", "simple", "economy"), ("alder", "beech", "both", "history")):
        bank[tag] = stage(tag, key)
        route = stage(tag, "routes")
        check(bank[tag], clip(route + stage(tag, term) - bank[ref]))
        updates[tag] = bank[tag] - clip(route)
    mean = 0.5 * (get("sumacbuy", "clean2_broad") + get("sumacbuy", "net_broad_lag_control"))
    check(bank["beech"], stage("sumac", "simple"))
    check(bank["alder"], stage("sumac", "both"))
    bank["mean"] = mean
    updates["mean"] = mean - bank["alder"]
    bank["sumac"] = stage("sumac", "average")
    check(bank["sumac"], final_stream(f, g, live, mean, bank["beech"], low, high))
    return bank, updates, low, high


def sensitivity(rows, g, f, base, low, high, goal):
    """Synthetic selection stress. 128 trials each with full and partial search.
    Each layer screens 512 histories and uses the top four signed columns,
    scaling each by its RMS on the search set before capping at .055.
    Repeated series signs are independent of the generated history bank.
    Frozen geometry, starts, masks and bounds are shared across trials.
    """
    r = g["first"]
    a = g["group"]
    rds = f.iloc[r]
    series = pd.factorize(rds.series)[0]
    codes = rds.groupby(["series", "demo"], sort=False).ngroup().to_numpy()
    rd = rds["round"].to_numpy()
    phase = np.where(rd <= 24, (rd - 1) // 12, 2 + (rd - 25) // 3)
    m = len(r)
    y = f.win.to_numpy()
    rng = np.random.default_rng(67125)
    shape = (128, series.max() + 1)
    signs = rng.choice((-1.0, 1.0), size=shape)[:, series]
    mask = rng.random(shape).argsort(axis=1).argsort(axis=1)[:, series] >= 20
    mask = np.vstack((np.ones_like(mask), mask))
    signs = np.vstack((signs, signs))
    signed = signs[:, a] * (y - base)
    scale = 4 * base * (1 - base)
    change = np.zeros_like(signed)
    mass_round = np.bincount(a, scale**2)
    clockcount = np.bincount(a)
    durations = np.resize([1, 2, 4], 512)
    tr = np.arange(len(mask))
    parts = dict(
        all_search=mask & (tr[:, None] < 128), partial_search=mask & (tr[:, None] >= 128), untouched_signs=~mask
    )
    for layer in range(1, 9):
        raw = rng.normal(size=(m, 512))
        v = np.zeros_like(raw)
        count = np.zeros_like(raw)
        for i in range(1, 5):
            prev = np.maximum(0, np.arange(m) - i)
            ok = (codes == codes[prev]) & (phase == phase[prev]) & (rd - rd[prev] == i)
            valid = ok[:, None] & (durations[None, :] >= i)
            v += raw[prev] * valid
            count += valid
        v /= np.maximum(count, 1)
        norm = np.sqrt((mask * mass_round) @ (v**2) + 1e-12)
        score = (np.add.reduceat((signed - change) * scale, r, axis=1) * mask) @ v / norm
        idx = np.argpartition(-abs(score), 3, axis=1)[:, :4]
        q = np.zeros((len(mask), m))
        for j in range(4):
            col = idx[:, j]
            factor = 0.012 * np.sign(score[tr, col]) * np.sqrt(mask @ clockcount) / norm[tr, col]
            q += np.clip(v[:, col].T * factor[:, None], -0.055, 0.055)
        change = np.clip(base + change + q[:, a] * scale, low, high) - base
        by = np.add.reduceat(2 * signed * change - change**2, r, axis=1)
        rms = np.add.reduceat(change**2, r, axis=1)
        for scope, sub in parts.items():
            keep = sub.any(1)
            w = sub[keep] / (sub[keep] @ clockcount)[:, None]
            gain = (w * by[keep]).sum(1)
            rows.append(
                dict(
                    split="strict",
                    policy="clock",
                    task="sign_scale",
                    scope=scope,
                    model=f"layer{layer}",
                    trials=len(gain),
                    median=np.median(gain),
                    p025=np.quantile(gain, 0.025),
                    p975=np.quantile(gain, 0.975),
                    shift_rms=np.sqrt((w * rms[keep]).sum(1)).mean(),
                    reference_gain=goal,
                )
            )


def verify_history(r):
    """Recompute both final tilts and erase future gun/step summaries.

    Erasure stress varies only inputs from sumacbuy.events. Keep earlier
    rounds in each demo through an absolute round cutoff (exclusive).
    Includes that cutoff in the output check. Thus the outcome of every
    cutoff remains unknown in this probe. Separate from the checks for
    scores, availability and earlier-round rosters.
    """
    import sumacbuy16 as sb

    z = sb.read()
    np.testing.assert_array_equal(z["r"], r)
    z["ids"] = sb.roster()[z["r"]]
    g = sb.roster_history(z)
    g["alder"] = sb.alder(g)
    raw = sb.events(g)
    x = sb.features(g, raw)
    sb.verify(g, x)
    fitted = sb.fit(g, z, x, "strict")
    keys = ["clean2_broad", "net_broad_lag_control"]
    for policy in ("clock", "review"):
        bank = sb.score(g, z, "strict", {k: fitted[k] for k in keys} | {"broad_double": x["broad_double"]}, policy)
        for key in keys:
            np.testing.assert_allclose(bank[key], load(f"sumacbuy-strict-{policy}", r, key)[0], atol=1e-9, rtol=0)
    changes = 0
    for k in [1, 7, 13, 18, 25]:
        keep = g["rr"] < k
        reduced = {key: np.where(keep[:, None], arr, 0) for key, arr in raw.items()}
        probe = sb.features(g, reduced)
        for key in ("broad", "broad_lag"):
            before = g["rr"] <= k
            np.testing.assert_array_equal(x[key][before], probe[key][before])
            changes += np.count_nonzero(x[key][~before] != probe[key][~before])
    assert changes > 0


def main():
    r, f, g, live, quiet, correction = panel()
    verify_history(r)
    rows = []
    y = f.win.to_numpy()
    depleted = np.flatnonzero(g["thin"])
    after = depleted[np.unique(g["group"][depleted], return_index=True)[1]]
    scopes = dict(
        all=np.arange(len(r)),
        quiet=np.flatnonzero(quiet),
        full=np.flatnonzero(live.all(1)),
        entry=g["first"],
        after_loss=after,
        reset=np.flatnonzero(f["round"] == 1),
        later=np.flatnonzero(f["round"] > 1),
    )
    for policy in ("clock", "review"):
        bank, updates, low, high = chain(r, f, g, live, correction, policy)
        key = list(bank)
        shifts = sum(updates.values())
        gradient = 2 * y - bank["sumac"] - bank["credit"]
        start = shifts * gradient
        other = (bank["sumac"] - bank["credit"] - shifts) * gradient
        for scope, ix in scopes.items():
            checks = [
                ("direct", "credit"),
                ("direct", "sumac"),
                ("credit", "sumac"),
                ("alder", "sumac"),
                ("mean", "sumac"),
            ]
            if scope == "all":
                checks = list(dict.fromkeys(list(pairwise(key)) + checks))
            frame = f.iloc[ix].reset_index(drop=True)
            w = weights(frame) if policy == "review" else np.ones(len(ix))
            evaluate(rows, "strict", policy, scope, frame, y[ix], {k: v[ix] for k, v in bank.items()}, checks, w)
            for rec in rows[-len(checks) :]:
                if rec["ref"] == "credit" and rec["model"] == "sumac":
                    rec["start"] = np.average(start[ix], weights=w)
                    rec["other"] = np.average(other[ix], weights=w)
                    rec["shift_rms"] = np.sqrt(np.average((bank["sumac"][ix] - bank["credit"][ix]) ** 2, weights=w))
                    assert abs(rec["start"] + rec["other"] - rec["gain"]) < 1e-9
                    print(
                        policy,
                        scope,
                        len(ix),
                        *(
                            round(rec[k], 6)
                            for k in ("base", "score", "gain", "low", "high", "start", "other", "shift_rms")
                        ),
                        flush=True,
                    )
        if policy == "clock":
            sensitivity(rows, g, f, bank["credit"], low, high, np.mean(start + other))
    df = pd.DataFrame(rows)
    for key in ["n", "rounds", "demos", "series", "changed", "changed_rounds", "up", "demo_up", "trials"]:
        df[key] = df[key].astype("Int64")
    df.to_csv(OUT / "kaurivalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
