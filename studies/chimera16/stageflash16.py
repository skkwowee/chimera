"""Which initially slow T teammates advance together after a flash?

Development replays. Primary clock is exact unique T detonation at 5v5.
Target is the radar site with greater summed T access at cutoff. Count
a non-thrower only below 60 units of travel in the last half second,
with >=150 route units to the site. Both named players must close within
the next two seconds; this is shared movement, not proof of coordination.
Check prior motion, time, thrower assignment, smoke and potential sight.
Early and late are before and from 40 seconds of elapsed round time.
Potential sight means unobstructed by static walls or estimated smoke
and within 53 degrees of aim, before adjusting for flash effects.
The blind proxy is a strictly contemporaneous zero-to-positive report.
Regular preplant clocks separately audit earlier throw opportunities with
as-of inventory and flashlinks. Neither flash exposure nor intent is known.
Recent losses refer to the last half second. Lagged is the preceding
half second. Second pools the two bins in an exploratory comparison.
Coarse windows use inferred links for a unique detonation and flash
onset, which can miss overlaps. Remaining_CT is a positive estimate
for any CT irrespective of thrower. Estimates use only earlier frames
and cutoff. The ordinary-window control rotates among living teammates.
Exclude candidates showing own recent loss or attributed detonation.
A release proxy may include drops. A remaining flash interval is estimated.
Approach requires 150 units of displacement, 150 closer to site and 150
greater progress to that site than the alternate. Broad drops this last
condition. Both require survival, so no deaths by construction in achieved
pairs. Other outcome associations are descriptive. Bootstrap intervals
are pointwise, grouping series with predictions fixed.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from pressmove16 import centers
from rotateroute16 import bootstrap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index
from tossvalue16 import paths


def norm(x):
    return np.linalg.norm(x, axis=-1)


def approaches(route, after, site, origin, later, alive):
    idx = np.arange(len(site))
    progress = route - after
    toward = progress[idx, site]
    displacement = norm(later - origin)
    # Reject jumps from mesh shortcuts. Dead, ended and missing stay zero.
    jump = (abs(progress) > np.minimum(720, 2 * displacement + 100)[:, None]).any(1)
    broad = alive & ~jump & (toward >= 150) & (displacement >= 150)
    return broad & (toward - progress[idx, 1 - site] >= 150), broad


def exact(d):
    with np.load(OUT / "popgrid-local.npz") as z:
        sel = z["who"] < 5
        r, tick, clock, j, xyz = [z[k][sel] for k in ("r", "tick", "clock", "who", "xyz")]
        np.testing.assert_array_equal(z["offsets"], [-64, -32, -16, -1, 0, 16, 32, 64, 128])
        x = z["x"][sel, :5]
        assert z["present"][sel, :5].all()
    with np.load(OUT / "popfield-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"][sel], z["tick"][sel]])
        lines, smoke, angle, ray, theta, route = [
            z[k][sel] for k in ("wall", "smoke", "angle", "clear_flash", "angle_flash", "route")
        ]
    with np.load(OUT / "popfire-targets-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"][sel], z["tick"][sel]])
        prior = z["prior"][sel]
    cur = x[:, 4]
    live = cur[:, :, 5] > 0
    assert live.all()
    n = len(r)
    q = np.arange(n)
    reach = np.exp(-route[:, :, 1] / 900)
    site = reach[:, :, :5].sum(2).argmax(1)
    near = reach[q, site]
    access = route[q, site, 1]
    path = route[q, site, 0] - access
    locus = centers(d.iloc[r])[q, site]
    direction = locus[:, None] - cur[:, :, :2]
    face = np.cos(np.deg2rad(cur[:, :, 3]) - np.arctan2(direction[:, :, 1], direction[:, :, 0]))
    inc = norm(np.diff(x[:, :, :, :3], axis=1))
    travel = inc[:, 1:].sum(1)
    group = (np.arange(5) != j[:, None]) & (travel[:, :5] < 60) & (access[:, :5] >= 150)
    before = inc[:, 0]
    strict = group & (before[:, :5] < 60)
    positions = cur[:, :, :3]
    pair = norm(positions[:, :, None] - positions[:, None])
    blast = norm(positions - xyz[:, None])
    static = lines & ~smoke & (angle <= 53)
    new = (cur[:, :, 14] > 0) & (x[:, 3, :, 14] == 0)
    onset = new * cur[:, :, 14].clip(0, 4)
    ct = new[:, 5:]
    contact = static[:, :5, 5:]
    incoming = static[:, 5:, :5].transpose(0, 2, 1)
    thrower = np.arange(5)[None, :] == j[:, None]
    team = np.c_[
        clock,
        near[:, :5].sum(1),
        near[:, 5:].sum(1),
        group.sum(1),
        travel[:, :5].sum(1),
        travel[:, 5:].sum(1),
        path[:, :5].clip(-250, 250).sum(1),
        contact.sum((1, 2)),
        incoming.sum((1, 2)),
        prior[:, :5].sum(1),
        prior[:, 5:].sum(1),
    ]
    a, b = np.triu_indices(5, 1)
    aidx, k = np.where(group[:, a] & group[:, b])
    u, v = a[k], b[k]
    other = (~thrower[aidx]) & (np.arange(5) != u[:, None]) & (np.arange(5) != v[:, None])
    # Control substitutes the closest non-pair T to the thrower.
    wrong = np.where(other, pair[aidx, j[aidx], :5], np.inf).argmin(1)
    assert (wrong != j[aidx]).all()

    def pool(*items):
        result = []
        for z in items:
            left, right = z[aidx, u].astype(float), z[aidx, v].astype(float)
            result.extend([left + right, np.abs(left - right)])
        return np.column_stack(result)

    delta = positions - x[:, 1, :, :3]
    own = np.exp(-pair[:, :5, 5:] / 800)
    momentum = np.c_[
        team[aidx],
        pool(
            access,
            near,
            face,
            before,
            travel,
            path.clip(-250, 250),
            cur[:, :, 5],
            cur[:, :, 7],
            prior[:, :, 0],
            prior[:, :, 1],
            prior[:, :, 2],
            own.max(2),
            contact.sum(2),
            incoming.sum(2),
        ),
        pair[aidx, u, v],
        (delta[aidx, u] * delta[aidx, v]).sum(1),
    ]
    timing = np.c_[momentum, pool(blast, ray.astype(float), theta), norm(locus - xyz[:, :2])[aidx]]
    side = np.c_[
        timing,
        new[:, :5].sum(1)[aidx],
        ct.sum(1)[aidx],
        onset[aidx, 5:].max(1),
        (near[:, 5:] * onset[:, 5:]).sum(1)[aidx],
    ]

    def role(who):
        return np.c_[
            pair[aidx, u, who] + pair[aidx, v, who],
            np.abs(pair[aidx, u, who] - pair[aidx, v, who]),
            face[aidx, who],
            travel[aidx, who],
            access[aidx, who],
            blast[aidx, who],
        ]

    def link(blind):
        foe = blind[:, None, 5:]
        return pool(blind[:, :5], (own * foe).max(2), (contact * foe).sum(2), (incoming * foe).sum(2))

    actual = link(onset)
    swapped = np.roll(onset.reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)
    forms = dict(
        motion=momentum,
        geometry=timing,
        team=side,
        link=np.c_[side, actual],
        wrong_link=np.c_[side, link(swapped)],
        named=np.c_[side, actual, role(j[aidx])],
        other=np.c_[side, actual, role(wrong)],
    )
    assert all(len(w) == len(aidx) and np.isfinite(w).all() for w in forms.values())
    # Separate endpoint and event labels after assembling all inputs.
    with np.load(OUT / "popgrid-local.npz") as z:
        endpoint = z["x"][sel, -1, :5]
        valid = z["present"][sel, -1, :5]
    with np.load(OUT / "popfire-targets-local.npz") as z:
        kills = z["death"][sel, :, :]
        hits = z["when"][sel, :, :]
    future = paths(d, r, endpoint[:, :, :3])
    y, broad = approaches(
        route[:, :, 1, :5], future, site, positions[:, :5], endpoint[:, :, :3], valid & (endpoint[:, :, 5] > 0)
    )
    together = y[aidx, u] & y[aidx, v]
    loose = broad[aidx, u] & broad[aidx, v]
    hidx, l = np.where(group)
    peer = np.where(
        (np.arange(5) != j[hidx, None]) & (np.arange(5) != l[:, None]), pair[hidx, j[hidx], :5], np.inf
    ).argmin(1)
    single = np.c_[
        team[hidx],
        access[hidx, l],
        face[hidx, l],
        before[hidx, l],
        travel[hidx, l],
        path[hidx, l].clip(-250, 250),
        cur[hidx, l, 5:8],
        prior[hidx, l],
        own[hidx, l].max(1),
        contact[hidx, l].sum(1),
        incoming[hidx, l].sum(1),
    ]
    common = np.c_[
        single,
        blast[hidx, l],
        theta[hidx, l],
        ray[hidx, l],
        new[hidx, :5].sum(1),
        ct[hidx].sum(1),
        onset[hidx, 5:].max(1),
    ]

    def feature(k):
        return np.c_[
            common,
            onset[hidx, k],
            (own[hidx, k] * onset[hidx, 5:]).max(1),
            (incoming[hidx, k] * onset[hidx, 5:]).sum(1),
            (contact[hidx, k] * onset[hidx, 5:]).sum(1),
        ]

    nextslot = (l + 1) % 5
    nextslot = np.where(nextslot == j[hidx], (nextslot + 1) % 5, nextslot)
    linked = feature(l)

    def teammate(k):
        return np.c_[linked, pair[hidx, l, k], face[hidx, k], travel[hidx, k], access[hidx, k], blast[hidx, k]]

    solo = dict(
        r=r[hidx],
        event=hidx,
        forms=dict(
            motion=single,
            team=common,
            link=linked,
            wrong_link=feature(nextslot),
            named=teammate(j[hidx]),
            other=teammate(peer),
        ),
        y=y[hidx, l],
        loose=broad[hidx, l],
        masks=dict(all=l >= 0, strict=strict[hidx, l], fresh_CT=ct[hidx].any(1), friendly=new[hidx, l]),
    )

    hurt = (hits[:, :5, 5:] <= 128).any(2)
    kill = (kills[:, :5, 5:] <= 128).any(2)
    death = (kills[:, 5:, :5] <= 128).any(1)
    masks = dict(
        all=aidx >= 0,
        strict=strict[aidx, u] & strict[aidx, v],
        fresh_CT=ct[aidx].any(1),
        no_CT=~ct[aidx].any(1),
        friendly=new[aidx, u] | new[aidx, v],
        early=clock[aidx] < 40,
        late=clock[aidx] >= 40,
        hidden=~(incoming[aidx, u] | incoming[aidx, v]).any(1),
    )
    labels = dict(
        hurt=hurt[aidx, u] | hurt[aidx, v], kill=kill[aidx, u] | kill[aidx, v], death=death[aidx, u] | death[aidx, v]
    )
    return solo, dict(
        r=r[aidx],
        event=aidx,
        u=u,
        v=v,
        forms=forms,
        masks=masks,
        y=together,
        outcomes=labels,
        loose=loose,
        available=group.sum(1),
        all_r=r,
        any_pair=(group & y).sum(1) >= 2,
        any_loose=(group & broad).sum(1) >= 2,
        clock=clock,
    )


def emission(d, r, recent):
    # The popfire log keeps non-gun weapon_fire, including utility and
    # knives. Its timing can corroborate a loss but cannot identify item.
    ticks = np.zeros(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        start = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"][:, 0]
        ticks[ix] = start[d["round"].to_numpy()[ix] - 1] + d.seconds.to_numpy(int)[ix] * 64
    keys = d.groupby(["series", "demo", "round"]).seconds.transform(lambda v: v.index.min()).to_numpy()
    ev = np.load(OUT / "popfire-local.npz")["events"]
    confirm = np.zeros(len(r), bool)
    for u, j in zip(*np.where(recent), strict=True):
        k = r[u]
        a, b = np.searchsorted(ev[:, 0], [keys[k], keys[k] + 1])
        _, time, who, _, gun, kind, _ = ev[a:b].T
        age = ticks[k] - time
        confirm[u] |= ((age >= 0) & (age < 48) & (gun == 0) & (kind == 2) & (who == j)).any()
    return confirm


def regular(d, h):
    # Ordinary preplant cutoff. Inventory losses approximate possible throws.
    r = np.flatnonzero((h[:, -1, :, 13].max(1) == 0) & ((h[:, -1, :5, 5] > 0).sum(1) >= 2))
    with np.load(OUT / "pressgrid-local.npz") as g:
        route, live = g["dist"][r, :, :, :, 0], g["live"][r]
    q = np.arange(len(r))
    near = np.exp(-route[:, :, -1] / 900) * live[:, None]
    target = near[:, :, :5].sum(2).argmax(1)
    access = route[q, target, -1]
    pressure = near[q, target]
    cur = h[r, -1]
    stride = norm(h[r, -1, :5, :3] - h[r, -2, :5, :3])
    slow = (stride < 60) & (access[:, :5] >= 150) & live[:, :5]
    earlier = norm(h[r, -2, :5, :3] - h[r, -3, :5, :3])
    stock = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -5:, :5, :6]
    inv = stock[:, :, :, 2]
    lost = (inv[:, 1:] < inv[:, :-1]) & live[:, None, :5]
    links = np.load(OUT / "flashlinks-local.npz")["age"][r, :5]
    left = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1]
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:].sum(1)
    source = lost.any(1) | (links >= 0).any(2)
    candidate = slow & ~source
    i, j = np.where(candidate)
    idx = r[i]
    clock = d.seconds.to_numpy()[idx]
    center = centers(d.iloc[r])[q, target]
    delta = center[i] - cur[i, j, :2]
    face = np.cos(np.deg2rad(cur[i, j, 3]) - np.arctan2(delta[:, 1], delta[:, 0]))
    enemy = np.exp(-norm(cur[i, j, None, :3] - cur[i, 5:, :3]) / 800) * live[i, 5:]
    base = np.c_[
        clock,
        clock**2,
        live[i].reshape(-1, 2, 5).sum(2),
        pressure[i, :5].sum(1),
        pressure[i, 5:].sum(1),
        slow[i].sum(1),
        (stride[i] * live[i, :5]).sum(1),
        stride[i, j],
        earlier[i, j],
        access[i, j],
        face,
        cur[i, j, 5:8],
        (route[i, target[i], -2, j] - access[i, j]).clip(-250, 250),
        enemy.max(1),
        enemy.sum(1),
        fire[i, j],
        fire[i, :5].sum(1),
        fire[i, 5:].sum(1),
        sight[i, j, 5:].sum(1),
        sight[i, 5:, j].sum(1),
    ]
    fresh = (links >= 0) & (links <= 32)
    previous = links > 32
    timing = np.c_[
        base,
        lost[i].sum(2),
        fresh[i, :, :5].sum((1, 2)),
        fresh[i, :, 5:].sum((1, 2)),
        previous[i, :, :5].sum((1, 2)),
        previous[i, :, 5:].sum((1, 2)),
        left[i, :5].sum(1),
        left[i, 5:].sum(1),
    ]
    peer = peer_index(live)[i, j]

    def cue(k):
        proximity = np.exp(-norm(cur[i, k, None, :3] - cur[i, 5:, :3]) / 800) * live[i, 5:]
        weight = np.exp(-norm(cur[i, k, None, :3] - cur[i, :5, :3]) / 800) * live[i, :5]
        return np.c_[
            left[i, k],
            fresh[i, :, k].sum(1),
            (left[i, 5:] * proximity).sum(1),
            (fresh[i, :, 5:].any(1) * proximity).sum(1),
            (source[i] * weight).sum(1),
        ]

    forms = dict(motion=base, team=timing, named=np.c_[timing, cue(j)], other=np.c_[timing, cue(peer)])
    release = lost[i, -1].any(1)
    older = lost[i, -2].any(1)
    verified = emission(d, r, lost[:, -1])[i]
    other_loss = (stock[:, -1] < stock[:, -2]) & live[:, :5, None]
    other_loss = other_loss[i] * (np.arange(5) != j[:, None])[:, :, None]
    smoke = other_loss[:, :, 1].any(1)
    he = other_loss[:, :, 3:].any((1, 2))
    controls = np.c_[base, smoke, he]
    forms.update(
        release=np.c_[base, release], lagged=np.c_[base, older], controls=controls, adjusted=np.c_[controls, release]
    )
    # Exploratory pooled one-second contrast with a preceding-second control.
    second = release | older
    previous_second = lost[i, :-2].any((1, 2))
    forms.update(second=np.c_[base, second], previous_second=np.c_[base, previous_second])
    # +2s labels from the next sampled cutoff. Death, no endpoint and
    # round end all count as no observed approach. Never use for inputs.
    keys = ["series", "demo", "round", "seconds"]
    later = d.iloc[r][keys].copy()
    later.seconds += 5
    b = pd.MultiIndex.from_frame(d[keys]).get_indexer(pd.MultiIndex.from_frame(later))
    paired = b >= 0
    np.testing.assert_array_equal(h[b[paired], -11], cur[paired])
    valid = paired | (round_limits(d)[r] < 128)
    end = h[np.where(paired, b, r), -7, :5]
    after = paths(d, r, end[:, :, :3])
    y, broad = approaches(
        route[:, :, -1, :5], after, target, cur[:, :5, :3], end[:, :, :3], (end[:, :, 5] > 0) & paired[:, None]
    )
    masks = dict(
        all=j >= 0,
        covered=valid[i],
        no_evidence=~source[i].any(1),
        loss_recent=release,
        second=second,
        previous_second=previous_second & ~second,
        lagged=older & ~release,
        emission=verified,
        isolated=release & ~smoke & ~he,
        smoke=smoke & ~release,
        other=he & ~release,
        nearly_still=release & (stride[i, j] < 20) & (earlier[i, j] < 20),
        loss_older=lost[i, :-1].any((1, 2)) & ~lost[i, -1].any(1),
        fresh_CT=fresh[i, :, 5:].any((1, 2)),
        older_CT=previous[i, :, 5:].any((1, 2)) & ~fresh[i, :, 5:].any((1, 2)),
        friendly=fresh[i, :, j].any(1),
        remaining_CT=(left[i, 5:] > 0).any(1),
    )
    return dict(
        r=idx,
        event=i,
        forms=forms,
        masks=masks,
        y=y[i, j],
        loose=broad[i, j],
        pair=y[i, j] & ((candidate & y)[i].sum(1) >= 2),
        source=source[i].any(1),
    )


def evaluate(d, z, split, name, test, pred, rows):
    y = z["y"].astype(float)
    pairs = [("team", "motion"), ("named", "team"), ("named", "motion"), ("named", "other")]
    if "link" in pred:
        pairs.extend([("link", "team"), ("link", "wrong_link"), ("named", "link")])
    if "geometry" in pred:
        pairs.extend([("geometry", "motion"), ("team", "geometry")])
    if name == "regular":
        pairs.extend(
            [
                ("release", "motion"),
                ("release", "lagged"),
                ("adjusted", "controls"),
                ("second", "motion"),
                ("second", "previous_second"),
            ]
        )
    for scope, mask in z["masks"].items():
        m = test & mask
        r = z["r"][m]
        if len(r) < 10 or d.series.iloc[r].nunique() < 2:
            continue
        stats = bootstrap(d, r)
        truth = y[m]
        for key, ref in pairs:
            if (
                name == "regular"
                and scope != "all"
                and (key, ref) not in [("release", "motion"), ("adjusted", "controls")]
            ):
                continue
            if (
                name != "regular"
                and scope != "all"
                and (key, ref) not in [("team", "motion"), ("named", "team"), ("named", "other")]
            ):
                continue
            a, b = pred[key][m], pred[ref][m]
            loss = (truth - a) ** 2
            delta = (truth - b) ** 2 - loss
            extra = dict()
            if "pair" in z:
                extra["pair_rate"] = z["pair"][m].mean()
                delta_rate = stats(truth - b)
                extra.update(residual=delta_rate["gain"], res_low=delta_rate["low"], res_high=delta_rate["high"])
            rows.append(
                dict(
                    task=name,
                    scope=scope,
                    split=split,
                    model=key,
                    ref=ref,
                    n=len(r),
                    anchors=len(np.unique(z["event"][m])),
                    positive=int(truth.sum()),
                    rate=truth.mean(),
                    loose=z["loose"][m].mean(),
                    forecast=a.mean(),
                    baseline=b.mean(),
                    brier=loss.mean(),
                    **extra,
                    **stats(delta),
                )
            )
    if name.startswith("pair"):
        for label, sub in {"approached": y > 0, "other": y == 0}.items():
            m = test & sub
            rows.append(
                dict(
                    task=name,
                    scope=label,
                    split=split,
                    n=int(m.sum()),
                    anchors=len(np.unique(z["event"][m])),
                    **{k: v[m].mean() for k, v in z["outcomes"].items()},
                )
            )
    # One top call per detonation plus conditional rank among actual successes.
    g = z["event"][test]
    h, first, ix = np.unique(g, return_index=True, return_inverse=True)
    truth = y[test]
    sizes = np.bincount(ix)
    success = np.maximum.reduceat(truth, first) > 0
    choice = success & (sizes > 1) & (np.minimum.reduceat(truth, first) == 0)
    r = z["r"][test][first]
    top = {}
    for k in pred:
        p = pred[k][test]
        chosen = p == np.maximum.reduceat(p, first)[ix]
        top[k] = np.bincount(ix, weights=chosen * truth) / np.bincount(ix, weights=chosen)
    for k in ["motion", "team", "named", "other"]:
        cmp = bootstrap(d, r)(top[k] - top["motion"])
        rows.append(
            dict(
                task=name,
                split=split,
                scope="top",
                model=k,
                ref="motion",
                n=len(h),
                positive=success.sum(),
                rate=top[k].mean(),
                forecast=np.maximum.reduceat(pred[k][test], first).mean(),
                contested=choice.sum(),
                top_conditional=top[k][choice].mean() if choice.any() else np.nan,
                random_conditional=(np.bincount(ix, weights=truth) / sizes)[choice].mean() if choice.any() else np.nan,
                **cmp,
            )
        )
    if name.startswith("pair"):
        first_index = np.flatnonzero(test)[first]
        assert np.array_equal(z["any_pair"][h], success)
        assert np.all(z["r"][first_index] == r)
        for key in ["named", "motion"]:
            p = pred[key][test]
            peak = np.maximum.reduceat(p, first)
            # Forecast the identified pair as a unit, not either player.
            for level in (0.05, 0.1):
                calls = peak >= level
                if not calls.any():
                    continue
                rows.append(
                    dict(
                        task=name,
                        scope="threshold",
                        model=key,
                        split=split,
                        threshold=level,
                        n=calls.sum(),
                        rate=top[key][calls].mean(),
                        forecast=peak[calls].mean(),
                        positive=top[key][calls].sum(),
                        any_pair=success[calls].mean(),
                    )
                )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    solo, pair = exact(d)
    regular_data = regular(d, h)
    loose = dict(pair, y=pair["loose"], any_pair=pair["any_loose"])
    rows = []
    for name, z in [("solo", solo), ("pair", pair), ("pair_broad", loose), ("regular", regular_data)]:
        r = z["r"]
        y = z["y"]
        for split in ["teams", "maps", "extra"]:
            test = (r >= n) == (split == "extra")
            pred = {k: np.full(len(y), np.nan) for k in z["forms"]}
            for a, b in sets(d, n, r, split):
                for k, x in z["forms"].items():
                    sc = StandardScaler()
                    model = LogisticRegression(C=0.004, max_iter=120)
                    model.fit(sc.fit_transform(x[a]).clip(-6, 6), y[a])
                    assert np.isnan(pred[k][b]).all() and model.n_iter_.max() < 120
                    pred[k][b] = model.predict_proba(sc.transform(x[b]).clip(-6, 6))[:, 1]
            assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
            evaluate(d, z, split, name, test, pred, rows)
            print(name, split, len(y[test]), y[test].sum(), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "stageflash.csv", index=False, float_format="%.9g")
    print(
        out.query("scope=='all' and model=='named' and ref=='motion'")[
            ["task", "split", "n", "anchors", "positive", "rate", "forecast", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
