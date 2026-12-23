"""Raspite. Which defenders pressure the last known carrier?

Development only. Spectator win odds for the shooter's side on the same
1,584 misses as Fornacite. Fit prices on 6,936 broader post-kill misses
before fold exclusions. Average over Mimetite Light probabilities of
the four shooter and priority rival death states through 64 ticks or
round end. Recompute profiles after removing those forecast dead with
poses and time frozen. The last Grovebomb inventory is an injury-time
snapshot within five seconds through the miss. The carrier may already
have changed or planted. Poses are at most eight ticks old. Estimate
open lines through static map and smoke with Roselite's eye to head or
body rays. These are geometry estimates. Omit flashes, reaction delay,
wall penetration and communication. No causal claims or player advice.

Base is Fornacite Full. Its carrier pressure includes maximum and total
of w = exp(-3D distance/500) across living CTs. Add six terms oriented
toward the shooter side, zero if last recorded carrier absent or dead in
that state. Level adds max and total of w times exp(-absolute vertical
gap/85). Look adds any open CT line and maximum gated aim score toward
the carrier. Use exp(-degrees off body/6 - distance/700) on open lines,
zero elsewhere. Site adds maximum and total of w times CT proximity to
the carrier's nearest site. Use Pyromorphite routes and exp(-route/700).
Full uses all three groups. Also drop groups individually and retain
only the aim or line flag for Look. Local replaces Look with maximum
and total of w gated by open lines. Fallback routes use direct distance.

Rotate refits with another living T as target where possible. Keep the
original survival gate. Matched chooses the alternative closest in site
access. Wrong_look rotates the Look group alone. Opposite uses the other
site. Shuffle reassigns vertical gap and CT site access among living
defenders, preserving raw distance. Reverse uses carrier to CT rays.
Old32 and Old64 use the previous inventory available at least 32 or 64
ticks ago with the same five-second maximum age. Prior uses earlier
positions for Level and Site only. Soon replaces Look by maxima over
six projections out to a second using only prefix motion. Short and
Long use 32 or 256 for the vertical scale. All controls perturb only
new terms and leave the Base features unchanged.

Direct omits survival. Wrong removes alternate players in the survival
states where possible. Frozen holds the six new features fixed across
states. Fixed rotates all six under Full's fitted coefficients. Swap
exchanges casualty roles. Delay uses older survival cues. Chain omits
the predicted first damage branches. Local_fit prices on the narrower
clocks. Outside prices on the remainder. First_train keeps first broad
miss each round. Ridge 20 unless 5 or 80 indicated.

Strict excludes both teams, tournament and map. Teams allows same map.
Maps excludes only the map. First keeps earliest eligible miss per round.
Peer requires a surviving historical carrier and another T at the miss.
Open and Closed split living carriers by at least one open CT line.
Positive Brier gain favors the second model. Intervals use 10,000 paired
whole-series resamples of fixed predictions without adjustment for
selection. Pilots informed this design. Alerts select first crossing
per round then highest probability. Median seconds until round end on
correct calls. Replays selected after scoring.
"""

import fornacitevalue16 as fo
import numpy as np
import pandas as pd
from fornacitevalue16 import ad, development, e, g, m, mi, p, py, st, va, wu


def rays(base):
    _, _, detail, *_ = py.r.motion(base)
    # Roselite orders pairs as rival, ally for either shooter side.
    direction = detail[..., :2] + detail[..., 2:].transpose(0, 1, 3, 2, 4)
    assert direction[..., 0].max() <= 1
    return dict(line=direction[0], soon=direction[1:].max(0))


def forms(z, live, wide=True):
    core = fo.forms(z, live, False)["full"]
    side = core[:, 0, None]
    j = np.arange(len(core))
    carrier = z["carry0"]
    k = carrier.argmax(1)
    present = (carrier & live).any(1)
    ct = live[:, 5:]

    def pair(x):
        return np.c_[x.max(1), x.sum(1)]

    def context(slot, weight, route="route", origin="x", distance="straight", flip=False, shift=None, scale=85):
        poses = z[origin]
        gap = np.abs(poses[j, slot, 2, None] - poses[:, 5:, 2])
        anchor = z[route][j, slot].argmin(1)
        if flip:
            anchor = 1 - anchor
        reach = np.exp(-z[route][j, 5:, anchor] / 700)
        if shift is not None:
            gap = gap[j[:, None], shift]
            reach = reach[j[:, None], shift]
        close = np.exp(-z[distance][j, slot, 5:] / 500) * ct
        level = pair(close * np.exp(-gap / scale))
        look = (z["line"][j, 5:, slot] * ct[:, :, None]).max(1)
        site = pair(close * reach)
        return np.c_[level, look, site] * weight[:, None]

    added = context(k, present)
    full = np.c_[core, side * added]
    if not wide:
        return dict(full=full)
    assign = fo.assign(live, k)
    access = np.exp(-z["route"][:, :5].min(2) / 700)
    gap = np.abs(access - access[j, k, None])
    candidate = live[:, :5] & (np.arange(5)[None, :] != k[:, None])
    matched = np.where(candidate.any(1), np.where(candidate, gap, np.inf).argmin(1), k)
    rotate = context(assign, present)
    shift = mi.l.rotate(np.c_[ct, np.zeros_like(ct)])[:, :5]
    shift = np.where(ct, shift, 0)
    assert shift.max() < 5
    active = ct & present[:, None]
    reverse = (z["line"][j, k, 5:] * active[:, :, None]).max(1)
    soon = (z["soon"][j, 5:, k] * active[:, :, None]).max(1)
    local = pair(np.exp(-z["straight"][j, k, 5:] / 500) * active * z["line"][j, 5:, k, 0])
    level = added[:, :2]
    look = added[:, 2:4]
    site = added[:, 4:]
    tests = dict(
        level=level,
        look=look,
        site=site,
        no_site=added[:, :4],
        no_look=np.c_[level, site],
        no_level=added[:, 2:],
        no_aim=np.c_[level, look[:, 0], site],
        no_line=np.c_[level, look[:, 1], site],
        rotate=rotate,
        matched=context(matched, present),
        wrong_look=np.c_[level, rotate[:, 2:4], site],
        local_ray=np.c_[level, local, site],
        reverse=np.c_[level, reverse, site],
        soon=np.c_[level, soon, site],
        shuffle=context(k, present, shift=shift),
        opposite=context(k, present, flip=True),
        prior=context(k, present, "old", "past", "prior"),
        short=context(k, present, scale=32),
        long=context(k, present, scale=256),
    )
    for delay in ("32", "64"):
        old = z["carry" + delay]
        tests["old" + delay] = context(old.argmax(1), (old & live).any(1))
    return dict(base=core, full=full, **{key: np.c_[core, side * v] for key, v in tests.items()})


def profiles(sub, a, v, wide=True):
    bank = {}
    for toggle in ((), (a,), (v,), (a, v)):
        live = sub["active"].copy()
        for player in toggle:
            live[np.arange(len(live)), player] = False
        for k, data in forms(sub, live, wide).items():
            bank.setdefault(k, []).append(data)
    return {k: np.stack(v, 1) for k, v in bank.items()}


def designs(base, b):
    geo = py.geography(base)
    geo["past"] = py.r.poses(base)[1]
    for key, name in (("straight", "x"), ("prior", "past")):
        x = geo[name][:, :, :3]
        geo[key] = np.linalg.norm(x[:, None] - x[:, :, None], axis=3)
    geo.update(fo.inventory(base))
    geo.update(rays(base))
    models = forms(geo, geo["active"])
    i = b["ix"]
    sub = {k: v[i] for k, v in geo.items()}
    banks = profiles(sub, b["actor"], b["priority"])
    for k, v in banks.items():
        np.testing.assert_allclose(models[k][i], v[:, 0])
    alt = va.alternatives(sub, b)["wrong"]
    full = banks["full"]
    frozen = full.copy()
    frozen[:, :, -6:] = full[:, :1, -6:]
    wrong = profiles(sub, *alt, False)["full"]
    probes = dict(wrong=wrong, frozen=frozen, fixed=banks["rotate"])
    np.testing.assert_allclose(full[:, 0], wrong[:, 0])
    peer = (sub["carry0"] & sub["active"]).any(1) & (sub["active"][:, :5].sum(1) > 1)
    np.testing.assert_allclose(full[~peer], banks["rotate"][~peer])
    return models, banks, probes, sub


def fit(base, b, arms, w, extra, terms, models, banks, probes, cv):
    # Reuse Stolzite's training splits and survival controls. Its three
    # reference positions here represent Base, Level and Look.
    names = {"base": "gear", "level": "armor", "look": "spacing"}

    def align(bank):
        return {names.get(k, k): v for k, v in bank.items()}

    pred, state, price = st.fit(base, b, arms, w, extra, terms, align(models), align(banks), probes, cv)
    mapping = {v: k for k, v in names.items()}

    def restore(name):
        for src, dst in mapping.items():
            if name.startswith(src):
                return dst + name[len(src) :]
        return name.removesuffix("_gear") + "_base" if name.endswith("_gear") else name

    scored = {
        restore(k).replace("local", "local_fit") if k in ("local", "local_gear") else restore(k): v
        for k, v in pred.items()
    }
    assert len(scored) == len(pred)
    return scored, state, price


def replay(b, sub, pred, state, price, lead, j, tag):
    row = b["frame"].iloc[j]
    owner = np.flatnonzero(sub["carry0"][j])
    details = "unknown"
    if len(owner):
        k = owner[0]
        alive = sub["active"][j, k]
        ct = sub["active"][j, 5:]
        details = (
            g.slot(k),
            bool(alive),
            np.round(sub["route"][j, k], 1) if alive else (),
            np.round(sub["straight"][j, k, 5:][ct], 1) if alive else (),
            np.round((sub["x"][j, 5:, 2] - sub["x"][j, k, 2])[ct], 1) if alive else (),
            np.round(sub["line"][j, 5:, k][ct], 4) if alive else (),
        )
    print(
        "replay",
        tag,
        row.series,
        row.demo,
        row["round"],
        b["t"][j],
        "elapsed",
        round(float(sub["elapsed"][j]), 2),
        "remaining",
        round(float(lead[j]), 2),
        "slots",
        g.slot(b["actor"][j]),
        g.slot(b["priority"][j]),
        "inventory age",
        sub["age"][j],
        "equipped zone",
        sub["status0"][j],
        "carrier live site routes CT distances relative heights line and aim",
        details,
        "outcome",
        b["outcome"][j],
        "state",
        np.round(state[j], 4),
        "prices",
        np.round(price[j], 4),
        "base level site look rotate direct full",
        np.round([pred[k][j] for k in ("base", "level", "site", "look", "rotate", "full_direct", "full")], 4),
        flush=True,
    )


def report(rows, b, sub, split, pred, state, price):
    win = b["outcome"][:, 2]
    loss = {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}
    ids = np.arange(len(win))
    first = e.first(b, ids)
    holder = (sub["carry0"] & sub["active"]).any(1)
    peer = holder & (sub["active"][:, :5].sum(1) > 1)
    recent = sub["age"] <= 32
    open_ct = (sub["line"][ids, 5:, sub["carry0"].argmax(1), 0] * sub["active"][:, 5:]).max(1) > 0
    scopes = dict(
        open=ids[holder & open_ct],
        closed=ids[holder & ~open_ct],
        all=ids,
        first=first,
        holder=ids[holder],
        peer=ids[peer],
        first_peer=first[peer[first]],
        recent=ids[holder & recent],
        stale=ids[holder & ~recent],
    )
    if split == "strict":
        assert abs(loss["base"].mean() - 0.145102) < 1.0e-6
        assert abs(loss["full"].mean() - 0.143900) < 1.0e-6
        assert abs(loss["no_site"].mean() - 0.144069) < 1.0e-6
        scopes.update(
            t=ids[b["actor"] < 5],
            ct=ids[b["actor"] >= 5],
            repeat=np.setdiff1d(ids, first),
            absent=ids[~holder],
            late=ids[sub["elapsed"] >= 60],
            fresh_peer=ids[peer & recent],
            common32=ids[holder & (sub["carry32"] & sub["active"]).any(1)],
            quiet=ids[holder & ~sub["status0"].any(1)],
        )
    for scope, idx in scopes.items():
        controls = (
            "base",
            "level",
            "no_look",
            "no_site",
            "no_level",
            "no_aim",
            "no_line",
            "rotate",
            "matched",
            "wrong_look",
            "old32",
            "full_direct",
        )
        if scope in ("all", "first"):
            controls = [k for k in pred if k != "full"]
        pairs = [(k, "full") for k in controls] + [("base", "look"), ("base", "level"), ("base_direct", "full_direct")]
        if scope in ("all", "first", "peer"):
            pairs += [
                ("base5", "full5"),
                ("base80", "full80"),
                ("base", "site"),
                ("base", "no_site"),
                ("base_direct", "base"),
                ("level_direct", "level"),
                ("look_direct", "look"),
            ]
            pairs += [(k + "_base", k) for k in ("local_fit", "outside", "first_train")]
        p.score(rows, b, split, scope, idx, pairs, loss, ["win"], "round")
        if split == "strict":
            matched = idx[sub["known"][idx]]
            rows.append(
                dict(
                    panel="inventory",
                    split=split,
                    scope=scope,
                    design="full",
                    endpoint="win",
                    n=len(idx),
                    one=pred["full"][idx].mean(),
                    two=win[idx].mean(),
                    matched=len(matched),
                    carrier=sub["carry0"][idx].any(1).sum(),
                    alive=holder[idx].sum(),
                    peer=peer[idx].sum(),
                    equipped=sub["status0"][idx, 0].sum(),
                    zone=sub["status0"][idx, 1].sum(),
                    age_ticks=np.median(sub["age"][matched]) if len(matched) else np.nan,
                )
            )
    print(split, {k: round(float(v.mean()), 6) for k, v in loss.items()}, flush=True)
    if split != "strict":
        return
    lead = wu.remaining(b)
    for key in ("base", "level", "look", "full_direct", "full"):
        v = pred[key]
        g.summarize(rows, b["frame"], "calibration", split, "all", key, ["win"], v[:, None], win[:, None])
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.00001)):
            mask = (v >= lo) & (v < hi)
            if mask.any():
                rows.append(
                    dict(
                        panel="bin",
                        split=split,
                        scope="all",
                        design=key,
                        endpoint="win",
                        threshold=lo,
                        n=mask.sum(),
                        one=v[mask].mean(),
                        two=win[mask].mean(),
                    )
                )
        for tag, val, target in (("win", v, win), ("loss", 1 - v, 1 - win)):
            idx = e.first_crossing(b, val, 0.8)
            ok = target[idx] > 0
            if not len(idx):
                continue
            rows.append(
                dict(
                    panel="alert",
                    split=split,
                    scope="round",
                    design=key,
                    endpoint=tag,
                    threshold=0.8,
                    n=len(idx),
                    one=val[idx].mean(),
                    two=ok.mean(),
                    count=ok.sum(),
                    rounds=len(first),
                    median_s=np.median(lead[idx[ok]]) if ok.any() else np.nan,
                )
            )
            if key == "full":
                for label, mask in (("hit", ok), ("miss", ~ok)):
                    q = idx[mask & peer[idx]]
                    if len(q):
                        delta = v - pred["base"]
                        j = q[np.argmax(delta[q] if tag == "win" else -delta[q])]
                        replay(b, sub, pred, state, price, lead, j, tag + " " + label)
    for key in ("base", "level", "no_look", "rotate", "wrong_look", "old32", "wrong", "full_direct"):
        diff = np.abs(pred[key] - pred["full"])
        rows.append(
            dict(
                panel="change",
                split=split,
                scope="all",
                design=key,
                endpoint="win",
                n=len(ids),
                one=diff.mean(),
                two=diff.max(),
                count=(diff >= 0.05).sum(),
            )
        )
    for key in ("base", "rotate", "wrong_look"):
        idx = ids[peer]
        j = idx[np.argmax(np.abs(pred["full"][idx] - pred[key][idx]))]
        replay(b, sub, pred, state, price, lead, j, key + " largest change")


def main():
    d = development()[0]
    base = p.sample(d)
    b, arms, w, _ = ad.dataset(base)
    extra, branch = mi.context(b, arms, w, base)
    models, banks, probes, sub = designs(base, b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), base["r"]):
        results = fit(base, b, arms, w, extra, branch["full"], models, banks, probes, cv)
        report(rows, b, sub, split, *results)
    pd.DataFrame(rows).to_csv(m.OUT / "raspitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
