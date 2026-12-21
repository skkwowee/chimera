"""Dependence within either team at fixed personal and cross-team risk.

Start with the held, five-second preplant distribution over all 1,024
loss sets from braidrate. For each possible opponent loss subset keep
its probability and all five conditional death risks on our team fixed.
Rebuild the conditional law with independent uniforms, or let players
share thresholds within subgroups. Average the separate T and CT changes,
so no prediction consumes a future loss or opponent set. This preserves
all ten marginal risks and all 25 cross-team pair risks. Raw independent
is a reference which breaks cross-team dependence too.

Shared means a team-wide common threshold for 10% of cases, mixed with
conditional independence. Rival uses a single threshold per group exposed
to the same threatening opponent. Nearest groups allies by nearest rival.
Wrong rotates the incoming threat assignment among live allies. These are
observer threat proxies. No awareness or communication is established.
Finish changes only the mass of hypothetical opponent wipes. Continue
changes only complementary branches. The end and ongoing subsets use
true remaining time for diagnostics after forecasting.

Sweep25 conditions each team in turn, with a 25% shared draw in
each update, then averages both team orders. Asymmetric uses 25% for
Ts and 10% for CTs. Attack and defend use 25% only for that side, with
conditional independence elsewhere. Local25 and local35 share uniforms
within connected components of allies under 500 units apart. False35
rotates cluster labels. Mix35 halves the change versus the initial law.
These two-side and proximity variants were added after inspecting earlier
strict results. Pair rates count unordered pairs. Given risks condition on
one member dying by considering both orders in the group of live pairs.
Both means deaths on both teams, regardless of weapon or role.

All development clocks, including rounds ending early. Equal clock
weights except for round wins (series then rounds then clocks). Pre-existing
held forecasts only, retaining their exact outer-fold exclusions. Nominal
paired series intervals hold models fixed and do not cover exploration.
"""

import argparse

import numpy as np
import pandas as pd
from braidtail16 import read
from cascadegrid16 import BACK
from defuseaudit16 import round_limits
from gapfresh16 import rotate
from history16 import OUT, development
from order16 import weights
from scipy.special import expit
from strandfit16 import SPLITS
from strandgrid16 import targets
from weavegrid16 import BITS, CELL, COUNT, LINKS, SETS, U, V

FIVE = SETS[:32, :5]
ALLY = (U // 5) == (V // 5)
PERSONAL = LINKS[:, ALLY]
CROSS = LINKS[:, ~ALLY]
PROJECT = np.eye(36)[CELL]
T, CT = np.indices((6, 6)).reshape(2, 36)
MARGIN = np.eye(11)[T - CT + 5]
SIGN = np.eye(3)[np.sign(T - CT) + 1]
PAIRS = COUNT.max(1) >= 2
BOTH = COUNT.min(1) >= 1
A, B = U[ALLY], V[ALLY]


def path(s):
    return OUT / f"baytail-{s}-local.npz"


def risk_groups(r, h):
    """Assign each live player to the highest current risk or nearest foe."""
    with np.load(OUT / "edgeboard-local.npz") as f:
        ix = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][ix], r)
        x = f["state"][ix]
        ready = x[:, :, 16]
        aim = x[:, :, 2]
        view = x[:, :, 9]
        near = x[:, :, 0]
        lane = np.maximum(f["forward"][ix, :, 0], f["side"][ix, :, :2].max(2))
    risk = (0.25 + 0.75 * ready) * (0.15 + 0.85 * aim) * (0.35 * near + 0.40 * view + 0.25 * lane)

    def danger(v):
        return v[:, BACK].reshape(-1, 10, 5).argmax(2)

    live = h[r, -1, :, 5] > 0
    peer = rotate(live)
    rival = danger(risk)
    wrong = np.take_along_axis(rival, peer, axis=1)
    loc = h[r, -1, :, :3]
    close = np.linalg.norm(loc[:, A] - loc[:, B], axis=2) < 500
    # Connected allies via edges strictly shorter than 500 game units.
    adjacency = np.zeros((len(r), 10, 10), bool)
    adjacency[:, A, B] = close
    adjacency[:, B, A] = close
    adjacency &= live[:, :, None] & live[:, None, :]
    group = np.broadcast_to(np.arange(10) % 5, live.shape)
    for _ in range(4):
        group = np.minimum(group, np.where(adjacency, group[:, None, :], 5).min(2))
    rotate_group = np.take_along_axis(group, peer, axis=1)
    return live, dict(nearest=danger(near), rival=rival, wrong=wrong, close=group, rotate=rotate_group), close


def independent(x):
    q = np.ones((*x.shape[:-1], 1))
    for j in range(5):
        add = x[..., j, None] * q
        q = np.concatenate([q - add, add], axis=-1)
    return q


def grouped(x, labels):
    """Exact threshold interval per group and candidate casualty set.

    For a group sharing U, dead players require U < p and survivors
    require U >= p. The interval length is their joint probability.
    Precompute all min and max combinations of five probabilities.
    """
    top = np.zeros((*x.shape[:-1], 1))
    bottom = np.ones_like(top)
    for j in range(5):
        top = np.concatenate((top, np.maximum(top, x[..., j, None])), 2)
        bottom = np.concatenate((bottom, np.minimum(bottom, x[..., j, None])), 2)
    if labels is None:
        return np.maximum(bottom - top[:, :, ::-1], 0)
    result = np.ones_like(top)
    index = np.arange(32)
    for j in range(5):
        mask = (labels == j) @ BITS[:5]
        rows = np.flatnonzero(mask)
        if not len(rows):
            continue
        # For the dead mask, complement all five bits, then restrict
        # to this group's members for the survivor upper bound.
        sub = index & mask[rows, None]
        row = rows[:, None]
        prod = np.maximum(bottom[row, :, sub] - top[row, :, sub[:, ::-1]], 0)
        result[rows] *= prod.transpose(0, 2, 1)
    return result


def one_side(law, live, groups, start):
    """Last dimension is the reshuffled team. Its foe is fixed."""
    denom = law.sum(2, keepdims=True)
    target = law @ FIVE
    x = np.divide(target, denom, out=np.zeros_like(target), where=denom > 0).clip(0, 1)
    result = {"free": independent(x) * denom, "common": grouped(x, None) * denom}
    for k, v in groups.items():
        result[k] = grouped(x, v[:, start : start + 5]) * denom
    other = live[:, 5 - start : 10 - start] @ BITS[:5]
    wiped = np.arange(32) == other[:, None]
    result["finish"] = np.where(wiped[:, :, None], result["free"], law)
    result["continue"] = np.where(wiped[:, :, None], law, result["free"])
    for p in result.values():
        np.testing.assert_allclose(p.sum(2), denom[:, :, 0], atol=1e-10)
        np.testing.assert_allclose(p @ FIVE, target, atol=1e-10)
    return result


def second(q, alpha, cluster=None):
    """Update the other side on the new law, preserving cross moments."""
    mass = q.sum(2, keepdims=True)
    x = np.divide(q @ FIVE, mass, out=np.zeros((*mass.shape[:2], 5)), where=mass > 0).clip(0, 1)
    v = independent(x)
    if alpha:
        v += (grouped(x, cluster) - v) * alpha
    return v * mass


def sweep(left, right, a, b, key="common", labels=None):
    def first(v, w):
        return v["free"] + w * (v[key] - v["free"])

    ct = None if labels is None else labels[:, 5:]
    ts = None if labels is None else labels[:, :5]
    t = second(first(left, a).swapaxes(1, 2), b, ct).swapaxes(1, 2)
    c = second(first(right, b).swapaxes(1, 2), a, ts)
    return 0.5 * (t + c).reshape(-1, 1024)


def choices(p, live, groups):
    orig = p.reshape(-1, 32, 32)
    left = one_side(orig, live, groups, 0)
    right = one_side(orig.transpose(0, 2, 1), live, groups, 5)

    def flatten(x):
        return x.reshape(-1, 1024)

    change = {k: 0.5 * flatten(left[k] + right[k].transpose(0, 2, 1)) for k in left}
    free = change["free"]
    common = change["common"]
    out = {
        "base": p,
        "free": free,
        "finish": change["finish"],
        "continue": change["continue"],
        "T": flatten(left["free"]),
        "CT": flatten(right["free"].transpose(0, 2, 1)),
        "half": 0.5 * (p + free),
        "shared": 0.9 * free + 0.1 * common,
        "strong": 0.75 * free + 0.25 * common,
    }
    for k in groups:
        out[k] = 0.9 * free + 0.1 * change[k]
    for method, a, b in [
        ("sweep", 0.0, 0.0),
        ("sweep10", 0.1, 0.1),
        ("sweep25", 0.25, 0.25),
        ("attack", 0.25, 0.0),
        ("defend", 0.0, 0.25),
        ("asymmetric", 0.25, 0.1),
        ("reverse", 0.1, 0.25),
    ]:
        out[method] = sweep(left, right, a, b)
    for method, alpha, key in [("local25", 0.25, "close"), ("local35", 0.35, "close"), ("false35", 0.35, "rotate")]:
        out[method] = sweep(left, right, alpha, alpha, key, groups[key])
    out["mix35"] = 0.5 * (p + out["local35"])
    solo = p @ SETS
    a = independent(solo[:, :5])
    b = independent(solo[:, 5:])
    out["independent"] = flatten(a[:, None, :] * b[:, :, None])
    np.testing.assert_allclose(out["continue"] + out["finish"], free + p, atol=1e-9)
    for key in (
        "free",
        "strong",
        "rival",
        "sweep",
        "sweep25",
        "asymmetric",
        "reverse",
        "local25",
        "local35",
        "false35",
        "mix35",
    ):
        np.testing.assert_allclose(out[key] @ CROSS, p @ CROSS, atol=1e-9)
    return out


def metrics(y, live, price, p):
    q = p @ PROJECT
    pair = p @ PERSONAL
    code = y @ BITS
    take = p[np.arange(len(y)), code]
    win = (p * price).sum(1)

    def error(z, index):
        return 1 + (z * z).sum(1) - 2 * z[np.arange(len(y)), index]

    cnt = COUNT[code]
    total = cnt.sum(1)
    delta = cnt[:, 0] - cnt[:, 1]
    alive = live.reshape(-1, 2, 5).sum(2)
    wipe = alive == cnt
    row = np.arange(len(y))
    pt = q.reshape(-1, 6, 6).sum(2)[row, alive[:, 0]]
    pc = q.reshape(-1, 6, 6).sum(1)[row, alive[:, 1]]
    tied = q[row, 6 * alive[:, 0] + alive[:, 1]]
    p_wipe = pt + pc - tied
    p_two = q @ (np.maximum(T, CT) >= 2)
    p_both = q @ (np.minimum(T, CT) >= 1)
    p_three = q @ (T + CT >= 3)
    loss = dict(
        roster=error(p, code),
        count=error(q, CELL[code]),
        margin=error(q @ MARGIN, delta + 5),
        direction=error(q @ SIGN, np.sign(delta) + 1),
        wipe=(p_wipe - wipe.any(1)) ** 2,
        co_loss=(p_two - PAIRS[code]) ** 2,
        both=(p_both - BOTH[code]) ** 2,
        three=(p_three - (total >= 3)) ** 2,
        quiet=(p[:, 0] - (code == 0)) ** 2,
        pairs=((pair - PERSONAL[code]) ** 2).sum(1),
        nll=-np.log(take.clip(min=1e-40)),
    )
    return loss, dict(
        win=win, pair=pair, tie=tied, eliminate=p_wipe, stack=p_two, opposing=p_both, quiet_probability=p[:, 0]
    )


def build(split):
    d, h = development()[:2]
    z = read(split)
    r = z["r"]
    live, groups, close = risk_groups(r, h)
    labels = targets()[r] > 0
    p = np.load(OUT / f"braidrate-{split}-pressure-local.npy", mmap_mode="r")
    assert len(r) == len(p)
    out = {}
    saved = {}
    for start in range(0, len(r), 384):
        u = slice(start, start + 384)
        v = p[u]
        price = expit(z["base"][u][:, CELL] + z["price"][u] @ SETS.T)
        solo = v @ SETS
        states = choices(v, live[u], {k: x[u] for k, x in groups.items()})
        for name, q in states.items():
            assert q.min() > -1e-9
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-8)
            np.testing.assert_allclose(q @ SETS, solo, atol=1e-8)
            if name in (
                "free",
                "strong",
                "shared",
                "sweep",
                "sweep10",
                "sweep25",
                "attack",
                "defend",
                "asymmetric",
                "reverse",
                "local25",
                "local35",
                "false35",
                "mix35",
            ):
                saved.setdefault(name, []).append(q @ PROJECT)
            loss, extras = metrics(labels[u], live[u], price, q)
            loss["win"] = (extras["win"] - d.win.to_numpy()[r[u]]) ** 2
            for task, val in {**loss, **{"pred_" + k: w for k, w in extras.items()}}.items():
                out.setdefault(name + "__" + task, []).append(val.copy())
        if start % 7680 == 0:
            print(split, start, len(r), flush=True)
    scores = {k: np.concatenate(v) for k, v in out.items()}
    with np.load(OUT / f"braidrate-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        for k, v in dict(roster="exact", count="counts", margin="margin", pred_win="win").items():
            np.testing.assert_allclose(scores["base__" + k], f["pressure_" + v], atol=1e-8)
    same = groups["rival"][:, A] == groups["rival"][:, B]
    np.savez(path(split), r=r, close=close, same=same, **scores)
    np.savez(OUT / f"baytail-{split}-counts-local.npz", r=r, **{k: np.vstack(parts) for k, parts in saved.items()})


def summary(split, d, h, end):
    from tidetail16 import intervals

    with np.load(path(split)) as f:
        r = f["r"]
        same, close = f["same"], f["close"]
        values = {}
        for key in f.files:
            if "__" in key:
                model, task = key.split("__")
                values.setdefault(model, {})[task] = f[key]
    frame = d.iloc[r]
    live = h[r, -1, :, 5] > 0
    label = targets()[r] > 0
    code = label @ BITS
    lost = COUNT[code]
    pairs = PERSONAL[code]
    eligible = live[:, A] & live[:, B]
    wipe = (lost == live.reshape(-1, 2, 5).sum(2)).any(1)
    raw = np.load(OUT / f"braidrate-{split}-pressure-local.npy", mmap_mode="r")
    single = raw @ SETS
    out = []

    def compare(scope, keep, keys, win=False):
        old = np.column_stack([values[a][task][keep] for a, b, task in keys])
        new = np.column_stack([values[b][task][keep] for a, b, task in keys])
        fr = frame.iloc[keep]
        w = weights(fr) if win else np.full(len(fr), 1 / len(fr))
        fields = intervals(fr, w, old - new)
        fields.update(base=w @ old, brier=w @ new, gain=w @ (old - new))
        out.extend(
            dict(split=split, scope=scope, n=len(fr), ref=a, model=b, task=task, **{k: v[j] for k, v in fields.items()})
            for j, (a, b, task) in enumerate(keys)
        )

    metrics0 = ["roster", "count", "margin", "direction", "pairs", "nll", "both", "wipe", "co_loss", "three", "quiet"]
    swaps = [("base", k) for k in values if k != "base"] + [
        ("wrong", "rival"),
        ("free", "rival"),
        ("free", "strong"),
        ("free", "shared"),
        ("rival", "shared"),
        ("sweep", "sweep25"),
        ("strong", "sweep25"),
        ("reverse", "asymmetric"),
        ("defend", "attack"),
        ("sweep25", "local25"),
        ("sweep25", "local35"),
        ("false35", "local35"),
        ("rotate", "close"),
    ]
    compare("all", r >= 0, [(a, b, q) for a, b in swaps for q in metrics0])
    compare("all", r >= 0, [(a, b, "win") for a, b in swaps], True)
    # Strong earlier continuation comparator using count estimates alone.
    with np.load(OUT / f"cresttail-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        pooled = 0.5 * (f["old"] + f["full"])
    diff = pooled - np.eye(36)[CELL[code]]
    values["pooled"] = dict(
        count=(diff**2).sum(1),
        margin=((diff @ MARGIN) ** 2).sum(1),
        direction=((diff @ SIGN) ** 2).sum(1),
        co_loss=(diff @ (np.maximum(T, CT) >= 2)) ** 2,
        three=(diff @ (T + CT >= 3)) ** 2,
    )
    compare(
        "all",
        r >= 0,
        [
            ("pooled", b, q)
            for b in ["strong", "sweep25", "free", "asymmetric", "local25", "local35", "mix35"]
            for q in values["pooled"]
        ],
    )
    if split == "strict":
        for name, keep in dict(
            end=end[r] <= 320,
            ongoing=end[r] > 320,
            actual_wipe=wipe,
            no_wipe=~wipe,
            at_risk=values["base"]["pred_eliminate"] > 0.1,
        ).items():
            contrast = [
                ("base", k)
                for k in [
                    "free",
                    "strong",
                    "finish",
                    "continue",
                    "sweep25",
                    "asymmetric",
                    "local25",
                    "local35",
                    "mix35",
                ]
            ]
            compare(
                name,
                keep,
                [
                    (a, b, q)
                    for a, b in contrast
                    for q in ["roster", "count", "direction", "wipe", "pairs", "both", "co_loss"]
                ],
            )
            compare(name, keep, [(a, b, "win") for a, b in contrast], True)
        for name, keep in dict(all=r >= 0, end=end[r] <= 320, ongoing=end[r] > 320).items():
            for task, y in dict(
                tie=(lost == live.reshape(-1, 2, 5).sum(2)).all(1),
                stack=PAIRS[code],
                eliminate=wipe,
                opposing=BOTH[code],
                quiet_probability=code == 0,
            ).items():
                for key in [
                    "base",
                    "independent",
                    "free",
                    "strong",
                    "sweep25",
                    "asymmetric",
                    "reverse",
                    "shared",
                    "local25",
                    "local35",
                    "false35",
                    "mix35",
                ]:
                    q = values[key]["pred_" + task]
                    out.append(
                        dict(
                            split=split,
                            scope="audit_" + name,
                            n=keep.sum(),
                            model=key,
                            task=task,
                            estimate=q[keep].sum(),
                            observed=y[keep].sum(),
                        )
                    )
        for scope, mask in dict(
            all=eligible,
            near=eligible & close,
            far=eligible & ~close,
            shared=eligible & same,
            distinct=eligible & ~same,
            attacker=eligible & (A < 5),
            defender=eligible & (A >= 5),
            near_shared=eligible & close & same,
        ).items():
            size = mask.sum()
            # Ratio over ordered pairs. A player's casualty appears once
            # for every live teammate in this subgroup at the cutoff.
            expected = ((single[:, A] + single[:, B]) * mask).sum()
            observed = (label[:, A].astype(float) + label[:, B])[mask].sum()
            hits = pairs[mask].sum()
            for key in [
                "base",
                "free",
                "independent",
                "shared",
                "strong",
                "rival",
                "wrong",
                "sweep25",
                "asymmetric",
                "reverse",
                "local25",
                "local35",
                "false35",
                "mix35",
            ]:
                q = values[key]["pred_pair"]
                out.append(
                    dict(
                        split=split,
                        scope="pair_" + scope,
                        n=size,
                        model=key,
                        task="pair_rate",
                        observed=hits,
                        estimate=q[mask].sum(),
                        given=2 * hits / observed,
                        predicted_given=2 * q[mask].sum() / expected,
                    )
                )
                values[key]["component"] = (((q - pairs) ** 2) * mask).sum(1)
            compare(
                "pair_" + scope,
                r >= 0,
                [
                    (a, b, "component")
                    for a, b in [
                        ("base", "strong"),
                        ("base", "free"),
                        ("wrong", "rival"),
                        ("base", "sweep25"),
                        ("reverse", "asymmetric"),
                        ("base", "local35"),
                        ("false35", "local35"),
                    ]
                ],
            )

        # Spectator diagnostics on every clock. Pick one allied pair
        # with highest joint mortality. Correct requires both selected
        # deaths inside five seconds. Fixed and shared alert clocks.
        for key in ["base", "free", "strong", "sweep25", "local25", "local35", "false35", "mix35"]:
            risks = values[key]["pred_pair"]
            idx = np.arange(len(r))
            choice = np.argmax(risks, axis=1)
            score = risks[idx, choice]
            hit = pairs[idx, choice]
            for threshold in (0.1, 0.2):
                for basis in ("own", "same"):
                    selector = score if basis == "own" else values["local35"]["pred_pair"].max(1)
                    keep = selector >= threshold
                    out.append(
                        dict(
                            split=split,
                            scope="alarm_" + basis,
                            task="top_pair",
                            model=key,
                            n=keep.sum(),
                            threshold=threshold,
                            estimate=score[keep].mean(),
                            observed=hit[keep].mean(),
                            hits=hit[keep].sum(),
                            eligible=PAIRS[code].sum(),
                        )
                    )
    return out


def score():
    d, h = development()[:2]
    end = round_limits(d)
    df = pd.DataFrame([row for split in SPLITS for row in summary(split, d, h, end)])
    df.to_csv(OUT / "baytail.csv", index=False, float_format="%.12f")
    print(
        df.query("split=='strict' and scope=='all' and ref=='base' and task in ['count','win']")[
            ["task", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(8)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split:
        build(args.split)
    else:
        if not args.score:
            for s in SPLITS:
                build(s)
        score()
