"""Beryl. Which moving endpoint opens a useful line after an injury?

Development spectator analysis only. Almandine +64 clocks one second
after fresh nonlethal preplant firearm injury. Include every other
living player quiet since injury-31, with a live opponent at the clock.
An actor can occur multiple times. The target of the fixed primary
comparison is the first unique opposing gun damage exchange by injury
tick 192. This player must have no discharge or opposing HP exchange
before tick 96. Price all five opponents plus null. Early, missing or
tied exchanges are null. No future action selects any forecast row.

Primary fixed before scoring. Strict six-state summed Brier. Compare
Zeolite projected lines over motion alone at this same cutoff. All
inputs use poses through +64, including 16-tick velocity, old headings,
current static potential sight, readiness, emission proxies and roster.
Refit occurrence, conditional opponent and timing heads without *any*
projection columns for Motion. Forward is Almandine Update: constant XY
velocities capped at 250 units/s. Stop both eye and torso at a wall.
Test potential rays through static map and smoke to either endpoint's
head or torso, preserving stance and heading. No future smoke or pose,
no floor prediction or hearing/perception assumption.

Further tests exploratory. Actor or Rival allows only that endpoint to
move. Reverse negates both velocities. Rotate refits after moving just
the four per-pair projected summaries among living rivals, retaining all
actor-level maxima. First prices any contact, Late the primary target,
Long requires one full second before personal action after +64. Give,
Safe and Traded require a Late link and, respectively, the actor dealing
first damage, killing the rival and living, or dying to that rival who
then dies to an ally. Follow-up deadline two seconds from first gun HP
or round end, any cause of death. Roles refits only the conditional
role while keeping the joint Forward link probabilities. Binary role
scores given a realized delayed link are diagnostics, never forecasts
for alert selection.

Profile uses distinct 8,16,32,64 tick line and projected horizontal
alignment values and the two one-sided ray summaries. Timing omits the
one-sided additions. Source omits the four timing bins. Actor maxima
use the same profile. Tail and Adjust separately shrink the top named
odds above .20 for Forward and Profile, scaling all five probabilities
by the same ratio. Fit a single nonpositive logit slope adjustment on
two inner out-of-series halves of each outer training set only, penalty
10. Test selection and alerts use held predictions. Spatial categories
use the predicted rays of both endpoints relative to the *same* rival.
Geometry rows are label-only checks for all living links. Opened counts
an observed potential line at +16,+32 or +64 after forecast with both
players alive, using contemporaneous smoke for that check only. Before
requires such a sample strictly before personal action. Geometry series
intervals concern the probability of at least one observed line.
These are overlapping opportunities and cannot establish player intent.
Every nominal lead is for this player only. Strict excludes event,
teams and map, refits overlap. Whole-series intervals resample at fixed
predictions. Positive gain always favors the named model. Alerts pick
the strongest eligible pair at the first threshold crossing per round.
Budget controls use retrospective thresholds. Event timings in examples
are ticks from this +64 forecast. Team slots are one-based.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from almandinecue16 import refresh, selection
from history16 import OUT
from peonycue16 import slot
from quincecue16 import odds
from redbudcue16 import identity
from reticlepath16 import movement
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats
from zeolitecue16 import bearing, cohort, conditional, features, follow, norm, wrap


def outcome_poses(g):
    # Independent future labels. No outcome geometry enters the features.
    with np.load(OUT / "refugegrid-local.npz") as f:
        np.testing.assert_array_equal(f["off"][[5, 14, 15, 17]], [0, 80, 96, 128])
        x = f["x"][:, [5, 14, 15, 17]]
        n = np.arange(len(x))
        keep = (x[n, 0, f["i"], 5] > 0) & (x[n, 0, f["j"], 5] > 0)
        for key in ("r", "tick", "i", "j"):
            np.testing.assert_array_equal(g[key], f[key][keep])
    return x[keep, 1:]


def probe(g, z):
    p = g["future"][:, 3]
    recent = g["future"][:, 1]
    v = (p[:, :, :3] - recent[:, :, :3]) * 0.5
    v[:, :, 2] = 0
    v *= np.minimum(1, 31.25 / norm(v).clip(min=1))[:, :, None]
    v *= ((p[:, :, 5] > 0) & (recent[:, :, 5] > 0))[:, :, None]
    head = p[:, :, :3].copy()
    head[:, :, 2] += 64 - 18 * p[:, :, 11]
    body = p[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * p[:, :, 11]
    q = z["q"]
    usable = np.unique(q)
    frame = z["allframes"].iloc[usable].reset_index(drop=True)
    bank = clouds(frame)
    later = outcome_poses(g)
    smoke = [clouds(frame.assign(seconds=frame.seconds + dt / 64)) for dt in (16, 32, 64)]
    observed = np.zeros((len(q), 5, 3), bool)
    result = np.zeros((len(q), 5, 5, 4), dtype="f")
    profile = np.zeros((len(q), 5, 4, 3), dtype="f")
    for name, indices in frame.groupby("map").indices.items():
        meshdata = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, meshdata)
        rows = usable[indices]
        u, w = np.where(z["ok"] & np.isin(q, rows)[:, None])
        origin = q[u]
        local = np.searchsorted(rows, origin)
        src = z["i"][u]
        dst = z["j"][u, w]
        ids = indices[local]

        def line(a, b, low, aim, scene=scene, ids=ids):
            ray = clear(scene, a, b) | clear(scene, a, low)
            good = np.flatnonzero(ray)
            ray[good] &= ~obscured(bank, ids[good], a[good], low[good])
            pointed = np.exp(-np.abs(wrap(bearing(b - a) - aim)) / 20) * ray
            return ray, pointed

        def path(own, rival, src=src, dst=dst, origin=origin, line=line):
            a = head[origin, src] + own
            b = head[origin, dst] + rival
            low = body[origin, dst] + rival
            direct, own_aim = line(a, b, low, p[origin, src, 3])
            _, back = line(b, a, body[origin, src] + own, p[origin, dst, 3])
            return np.c_[direct, own_aim, np.exp(-norm(b - a) / 800) * direct, back]

        result[u, w, 0] = path(0.0, 0.0)
        for key, sign in [(1, 1), (2, -1)]:
            for t, shift in enumerate(movement(scene, head[rows], body[rows], sign * v[rows])):
                a = shift[local, src]
                b = shift[local, dst]
                if not t and key == 2:
                    continue
                joint = path(a, b)
                if key == 1:
                    profile[u, w, t] = joint[:, [0, 1, 3]]
                if t:
                    weight = [0.0, 1.0, 0.8, 0.5][t]
                    result[u, w, key] = np.maximum(result[u, w, key], joint * weight)
                    if key == 1:
                        result[u, w, 3] = np.maximum(result[u, w, 3], path(a, 0.0) * weight)
                        result[u, w, 4] = np.maximum(result[u, w, 4], path(0.0, b) * weight)
        for k in range(3):
            view = later[origin, k]
            first = view[np.arange(len(view)), src]
            other = view[np.arange(len(view)), dst]
            m = (first[:, 5] > 0) & (other[:, 5] > 0)
            a = first[m, :3].copy()
            b = other[m, :3].copy()
            low = b.copy()
            a[:, 2] += 64 - 18 * first[m, 11]
            b[:, 2] += 64 - 18 * other[m, 11]
            low[:, 2] += 45 - 14 * other[m, 11]
            test = clear(scene, a, b) | clear(scene, a, low)
            hit = np.flatnonzero(test)
            test[hit] &= ~obscured(smoke[k], ids[m][hit], a[hit], low[hit])
            observed[u[m], w[m], k] = test
        del scene, mesh, meshdata, path, line
    return result, profile, observed


def inputs():
    g, original = cohort()
    follow(g, original)
    _, new, z = refresh(g, original)
    paths, traces, observed = probe(new, z)
    x = features(new, z, paths)
    z.update(paths=paths, trace=traces, observed=observed)
    print("probe", paths.shape, (~z["clear"].any(1) & z["opening"].any(1)).sum(), flush=True)
    return g, z, x


def design(z, x, name):
    if name == "forward":
        return x
    result = {key: x[key].copy() for key in ("event", "route", "price")}
    if name in ("profile", "source", "timing"):
        traces = z["trace"].reshape(len(z["q"]), 5, -1)
        # Separately test each timing and which endpoint would be enough.
        specific = np.concatenate((traces, z["paths"][:, :, 3:, 0]), axis=2)
        if name == "source":
            specific = specific[:, :, 12:]
        if name == "timing":
            specific = specific[:, :, :12]
        result["event"] = np.c_[result["event"], specific.max(1)]
        result["route"] = np.concatenate([result["route"], specific], 2)
        result["price"] = np.concatenate([result["price"], specific], 2)
        return result
    if name == "motion":
        block = np.zeros_like(z["paths"][:, :, 1])
    elif name == "rotate":
        block = z["paths"][np.arange(len(z["q"]))[:, None], z["peer"], 1]
    else:
        block = z["paths"][:, :, {"actor": 3, "rival": 4, "reverse": 2}[name]]
    # Remove or replace ALL projected summaries, even the two maxima
    # in the final actor-level timing inputs.
    result["route"][:, :, 21:25] = block
    result["event"][:, 17:21] = block.max(1)
    result["price"][:, :, 21:25] = block
    result["price"][:, :, -2:] = block.max(1)[:, None, [1, 3]]
    if name == "rotate":
        assert np.array_equal(result["event"], x["event"])
    return result


def forecast(x, z, a, b, roles=False, brief=False):
    assert not (a & b).any()
    first = z["first"]
    late = z["yes"]
    probability = odds(x["event"], a, b, first)[:, None]
    mass = probability * identity(x["route"], a, b, z | dict(yes=first))
    out = {"first": mass, "late": mass * conditional(x["price"], z, a, b, first, late)}
    if not brief:
        out["long"] = mass * conditional(x["price"], z, a, b, first, z["lead"] >= 128)
    if roles:
        for role in ["give", "safe", "traded"]:
            out[role] = conditional(x["price"], z, a, b, late, z[role])
    return out


def tail(z, x, train, raw, series):
    from scipy.special import expit, logit

    ids, counts = np.unique(series[train], return_counts=True)
    group = np.isin(series, ids[np.argsort(-counts, kind="stable")[::2]])
    # Fit only within outer training. A series never calibrates a model
    # that saw that series while learning its contact forecasts.
    heldout = np.zeros((len(train), 5))
    for part in [group, ~group]:
        held = train & part
        learn = train & ~part
        assert not set(series[learn]) & set(series[held])
        heldout[held] = forecast(x, z, learn, held, brief=True)["late"]
    p = heldout[train]
    correct = (p.argmax(1) == z["outcome"][train]) & z["yes"][train]
    top = logit(p.max(1).clip(1e-9, 1 - 1e-9))
    excess = (top - logit(0.20)).clip(min=0)
    change = 0.0
    for _ in range(10):
        y = expit(top + change * excess)
        grad = excess @ (y - correct) + 10 * change
        hess = (excess**2) @ (y * (1 - y)) + 10
        change = np.clip(change - grad / hess, -1.0, 0.0)
    high = raw.max(1).clip(1e-9, 1 - 1e-9)
    ln = logit(high)
    ratio = expit(ln + change * (ln - logit(0.20)).clip(min=0)) / high
    return raw * ratio[:, None]


def fit(g, z, x, split):
    train, test = g["folds"][split]
    q = z["q"]
    n = len(q)
    keep = test[:, q].any(0)
    assert keep.sum() == test[:, q].sum()
    series = z["frame"].series.to_numpy()
    names = ["forward", "motion", "profile"]
    if split == "strict":
        names += ["reverse", "rotate", "actor", "rival", "timing", "source"]
    bank = {}
    for name in names:
        current = design(z, x, name)
        out = {}
        for tr, te in zip(train, test, strict=True):
            a = tr[q]
            b = te[q]
            if not b.any():
                continue
            pred = forecast(current, z, a, b, roles=name in ("forward", "motion", "profile"))
            if name in ("forward", "profile"):
                pred["tail"] = tail(z, current, a, pred["late"], series)
            for key, p in pred.items():
                if key not in out:
                    out[key] = np.zeros((n, 5))
                out[key][b] = p
        bank[name] = out
        print("fit", name, split, flush=True)
    bank["tail"] = {"late": bank["forward"].pop("tail")}
    bank["adjust"] = {"late": bank["profile"].pop("tail")}
    for values in bank.values():
        for k, p in values.items():
            assert np.isfinite(p).all() and not p[~keep].any()
            if k in ("late", "first", "long"):
                assert not p[~z["ok"]].any() and np.all(p.sum(1) < 1.000001)
    return keep, bank


def opportunities(z):
    line = z["paths"][:, :, :, 0] > 0
    hidden = z["ok"] & ~line[:, :, 0]
    ahead, back, solo, rival = [line[:, :, k] for k in range(1, 5)]
    return dict(
        visible=z["ok"] & ~hidden,
        hidden=hidden,
        opening=hidden & ahead,
        reverse=hidden & back,
        closed=hidden & ~ahead,
        actor_only=hidden & ahead & solo & ~rival,
        rival_only=hidden & ahead & rival & ~solo,
        joint_only=hidden & ahead & ~solo & ~rival,
        either=hidden & ahead & solo & rival,
        rejected=hidden & ~ahead & (solo | rival),
    )


def geometry(z, rows):
    rival = np.arange(5) == z["outcome"][:, None]
    link = rival & z["yes"][:, None]
    first = rival & z["first"][:, None]
    actual = z["observed"]
    for name, m in opportunities(z).items():
        u, v = np.where(m)
        idx = u[link[u, v]]
        lines = actual[u, v]
        yes = lines.any(1)
        record = dict(
            split="strict",
            task="geometry",
            metric="opportunity",
            scope=name,
            n=len(u),
            opened=yes.sum(),
            before=(lines & ((z["lead"][u] - 64)[:, None] > [16, 32, 64])).any(1).sum(),
            first=first[u, v].sum(),
            events=len(idx),
            give=z["give"][idx].sum(),
            safe=z["safe"][idx].sum(),
            traded=z["traded"][idx].sum(),
            long=(z["lead"][idx] >= 128).sum(),
            **stats(z["frame"].iloc[u], yes.astype(float)),
        )
        rows.append(record)
        print("geometry", name, len(u), yes.sum(), len(idx), record["give"], record["safe"], flush=True)


def compare(z, used, rows, split, task, target, name, p, ref, base):
    row = np.arange(len(used))
    label = np.where(target, z["outcome"], 5)

    def losses(a):
        d = np.c_[a, 1 - a.sum(1)]
        prob = d[row, label]
        return dict(
            brier=(d * d).sum(1) + 1 - 2 * prob,
            nll=-np.log(prob.clip(min=1e-12)),
            error=(a.argmax(1) != label) * 1.0,
            marginal=(a.sum(1) - target) ** 2,
        )

    old, new = losses(base), losses(p)
    scopes = {"all": used}
    if split == "strict" and task == "late" and ref == "motion":
        unseen = ~z["clear"].any(1)
        opening = z["opening"].any(1)
        scopes.update(
            hidden=used & unseen, open=used & unseen & opening, closed=used & unseen & ~opening, visible=used & ~unseen
        )
    for metric, y in new.items():
        for scope, m in scopes.items():
            if scope != "all" and metric != "brier":
                continue
            eval_mask = m & target if metric == "error" else m
            gain = old[metric][eval_mask] - y[eval_mask]
            rec = dict(
                split=split,
                task=task,
                scope=scope,
                metric=metric,
                model=name,
                ref=ref,
                n=eval_mask.sum(),
                events=target[eval_mask].sum(),
                old=old[metric][eval_mask].mean(),
                score=y[eval_mask].mean(),
                previous=(base.argmax(1)[eval_mask] == label[eval_mask]).sum(),
                correct=(p.argmax(1)[eval_mask] == label[eval_mask]).sum(),
                prior=base[eval_mask].sum(),
                predicted=p[eval_mask].sum(),
                gain=gain.mean(),
                **stats(z["frame"].loc[eval_mask], gain),
            )
            rows.append(rec)
            if metric == "brier" and scope == "all":
                print(
                    "score",
                    split,
                    task,
                    name,
                    ref,
                    rec["n"],
                    rec["events"],
                    rec["previous"],
                    rec["correct"],
                    *[round(rec[key], 7) for key in ("old", "score", "gain", "series_low", "series_high")],
                    flush=True,
                )


def measure(z, used, rows, split, bank):
    target = z["yes"]
    regular = bank["forward"]
    for task, truth in [("first", z["first"]), ("late", target), ("long", target & (z["lead"] >= 128))]:
        for key, p in bank.items():
            if key == "forward" or task not in p:
                continue
            if key == "adjust":
                compare(z, used, rows, split, task, truth, key, p[task], "profile", bank["profile"][task])
            elif key in ("source", "timing"):
                compare(z, used, rows, split, task, truth, "profile", bank["profile"][task], key, p[task])
            elif key in ("profile", "tail"):
                compare(z, used, rows, split, task, truth, key, p[task], "forward", regular[task])
            else:
                compare(z, used, rows, split, task, truth, "forward", regular[task], key, p[task])
    ids = np.where(used & target)[0]
    enemy = z["outcome"][ids]
    for role in ["give", "safe", "traded"]:
        truth = target & z[role]
        for name, ref in [("forward", "motion"), ("profile", "forward")]:
            p = bank[name]
            a = bank[ref]
            y = z[role][ids]
            new = p[role][ids, enemy]
            old = a[role][ids, enemy]
            gain = (old - y) ** 2 - (new - y) ** 2
            rows.append(
                dict(
                    task=role,
                    metric="conditional",
                    model=name,
                    ref=ref,
                    n=len(ids),
                    scope="first_link",
                    split=split,
                    old=((old - y) ** 2).mean(),
                    score=((new - y) ** 2).mean(),
                    gain=gain.mean(),
                    events=y.sum(),
                    **stats(z["frame"].iloc[ids], gain),
                )
            )
            compare(z, used, rows, split, role, truth, name, p["late"] * p[role], ref, a["late"] * a[role])
            compare(z, used, rows, split, role, truth, name, p["late"] * p[role], ref + "_roles", p["late"] * a[role])


def alerts(g, z, used, rows, split, bank):
    for task, truth in [("late", z["yes"]), ("long", z["yes"] & (z["lead"] >= 128))]:
        for name, p in bank.items():
            if task not in p:
                continue
            forecast = p[task]
            best = forecast.argmax(1)
            top = forecast.max(1)
            hit = truth & (best == z["outcome"])
            for threshold in (None, 0.10, 0.20, 0.30, 0.40, 0.50):
                ids, cut = selection(z, used, forecast, threshold)
                if not len(ids):
                    continue
                early = z["lead"][ids] < (128 if task == "long" else 96)
                right = z["first"][ids] & (best[ids] == z["outcome"][ids])
                matched = ids[hit[ids]]
                line = z["observed"][ids, best[ids]].any(1)
                rec = dict(
                    split=split,
                    task=task,
                    scope="one_round",
                    model=name,
                    n=len(ids),
                    threshold=cut,
                    events=len(matched),
                    predicted=top[ids].sum(),
                    metric="call" if threshold else "budget",
                    early=early.sum(),
                    premature=(early & right).sum(),
                    wrong=(~early & z["first"][ids] & ~right).sum(),
                    absent=(~early & ~z["first"][ids]).sum(),
                    opened=line.sum(),
                    miss_line=(line & ~hit[ids]).sum(),
                    give=z["give"][matched].sum(),
                    safe=z["safe"][matched].sum(),
                    traded=z["traded"][matched].sum(),
                    long=(z["lead"][matched] >= 128).sum(),
                    action=(z["lead"][matched].mean() - 64) / 64 if len(matched) else np.nan,
                    damage=(z["hp"][matched].mean() - 64) / 64 if len(matched) else np.nan,
                )
                rows.append(rec)
                if threshold is None and split == "strict":
                    print(
                        "budget",
                        task,
                        name,
                        rec["events"],
                        round(rec["predicted"], 2),
                        rec["early"],
                        rec["wrong"],
                        rec["absent"],
                        rec["safe"],
                        flush=True,
                    )
            if split == "strict" and task == "late":
                example(g, z, used, bank, name, best, hit, top)
                bins = np.array([0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
                bucket = np.digitize(top, bins) - 1
                for i in np.unique(bucket[used]):
                    m = used & (bucket == i)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope="all",
                            metric="calibration",
                            model=name,
                            threshold=bins[i],
                            n=m.sum(),
                            predicted=top[m].sum(),
                            events=hit[m].sum(),
                        )
                    )


def example(g, z, used, bank, name, best, hit, top):
    if name != "profile":
        return
    row = np.arange(len(best))
    old = bank["motion"]["late"][row, best]
    base = bank["forward"]["late"][row, best]
    adj = bank["adjust"]["late"][row, best]
    pts = opportunities(z)
    for kind in ("actor_only", "rival_only", "joint_only", "either"):
        use = used & pts[kind][row, best]
        options = [
            ("safe", hit & z["safe"]),
            ("traded", hit & z["traded"]),
            ("noline", ~hit & ~z["observed"][row, best].any(1) & (z["lead"] > 192)),
        ]
        for typ, yes in options:
            ids = np.where(use & yes)[0]
            if not len(ids):
                continue
            k = ids[(top[ids] - old[ids]).argmax()]
            rival = best[k]
            f = z["frame"].iloc[k]
            q = z["q"][k]
            print(
                "story",
                kind,
                typ,
                f.demo,
                f["round"],
                f.seconds,
                z["r"][k],
                z["tick"][k],
                slot(g["i"][q]),
                slot(g["j"][q]),
                "forecast",
                slot(z["i"][k]),
                slot(z["j"][k, rival]),
                *[round(v[k], 4) for v in (old, base, top, adj)],
                "probe",
                z["trace"][k, rival, :, 0].astype(int),
                "observed",
                z["observed"][k, rival].astype(int),
                "give",
                z["give"][k],
                "action_hp_own_rival",
                *[
                    int(z[key][k] - 64) if z[key][k] < 999 and (key != "their_end" or hit[k]) else "-"
                    for key in ("lead", "hp", "own_end", "their_end")
                ],
                flush=True,
            )


def main():
    g, z, x = inputs()
    rows = []
    geometry(z, rows)
    for split in g["folds"]:
        used, bank = fit(g, z, x, split)
        measure(z, used, rows, split, bank)
        alerts(g, z, used, rows, split, bank)
    pd.DataFrame(rows).to_csv(OUT / "berylcue.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
