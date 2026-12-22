"""Camellia. Update injury-time forecasts one second later.

Primary fixed before scoring. Among development impacts where the round
is still open by tick +64, compare injured-side Brier for Fresh vs Stale
in strict transfer. Both models get +64 HP, gear, live roster, plant status,
clock and the last half second of action packets. Stale freezes positions,
angles, lines, smoke and flash visibility at the injury. Fresh updates
them at +64. Wrong cycles each living teammate's directed geometry with
its opponents, keeping present loadout and objective pressure. Stock sees
no geometry. C4 possession and kits are impact proxies, removed after
observed death or planting, not exact inventory after handoffs.

Compare direct Fresh against Path conditioning on four possible next 2 s
outcomes (each side losing anyone or not), averaged with a held joint
forecast. Plain multiplies separate side forecasts. Gate puts more weight
on Path as the casualty distribution concentrates, Reverse the opposite.
No realized future deaths enter held forecasts. All fits including roster
priors use only legal outer training folds. Impact is frozen Aster Certain
on the same clocks. Overlapping development panels and series intervals
with fixed forecasts. These are spectator associations.

First selects the earliest qualifying injury before checking whether
the round is open, not a later replacement. Full includes known final
answers at stopped rounds for both updates. It is an accounting check,
not a prospective score. The live cohort does not require the original
shooter, victim or their support to survive. One absent frame falls back
to the latest consistent historical pose. Timing is 64 ticks per second.
"""

import numpy as np
import pandas as pd
from bayberrybank16 import signals
from gapfresh16 import rotate
from salalbank16 import geometry
from scipy.special import expit
from willowfinvalue16 import (
    CACHE,
    OUT,
    common,
    design,
    evaluate,
    first,
    fit,
    folds,
    intercept,
    objective,
    offset,
    routes,
    setup,
    splits,
)
from yarrowbaygrid16 import GRID


def inputs64(z):
    r, t = z["r"], z["t"]
    n = len(r)
    with np.load(OUT / "refugegrid-local.npz") as f:
        ongoing = f["remaining"][t["e"]] > 64
        planted = f["plant"][t["e"]] <= t["clock"] + 64
    with np.load(GRID) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        grid = f["x"][:, :17].copy()
    row = np.arange(n)[:, None]
    alive = t["dt"][row, t["order"]] > 64
    missing = ongoing & ((grid[:, -1, :, 5] > 0) != alive).any(1)
    # Recover an absent tick from strictly earlier telemetry.
    for i in np.flatnonzero(missing):
        matches = np.flatnonzero(((grid[i, :, :, 5] > 0) == alive[i]).all(1))
        grid[i, -1] = grid[i, matches[-1]]
    np.testing.assert_array_equal(grid[ongoing, -1, :, 5] > 0, alive[ongoing])
    grid[~ongoing, -1] = grid[~ongoing, 0]

    with np.load(CACHE) as f:
        np.testing.assert_array_equal(t["e"].shape, f["tick"].shape)
        np.testing.assert_array_equal(t["clock"], f["tick"])
        fields = f["fields"]
    fields[:, :, 1:3] = False
    fields[planted, :, 0] = False
    return grid, fields, ongoing, planted, missing


def prepare(z, grid, fields, ongoing, planted):
    t, r, d = z["t"], z["r"], z["d"]
    n = len(r)
    row = np.arange(n)[:, None]
    order = t["order"]
    now = grid[:, -1].astype(float)
    live = now[:, :, 5] > 0
    age = z["clock"] + 1
    now[:, :, 13] = planted[:, None]
    arena = pd.get_dummies(d["map"]).to_numpy(float)[r]
    pos = now[row, order]
    active = pos[:, :, 5] > 0
    sig = signals(t, grid, np.full(n, 64))
    hits = sig.max(2)

    def pool(x):
        return x.reshape(n, 2, 5, -1).sum(2).reshape(n, -1)

    count = pool(active)
    packet = pool(active[:, :, None] * hits)
    status = np.c_[
        count,
        pool(pos[:, :, 5:8] * active[:, :, None]),
        count == 1,
        z["side"],
        z["fatal"],
        packet,
        planted,
        z["side"] * planted,
        np.exp((age.clip(max=115) - 115) / 15) * z["side"],
    ]
    observed = t["geom"][:, 3].copy()
    observed[ongoing] = geometry(d, pos[ongoing, None], r[ongoing], age[ongoing, None])[:, 0]
    route = routes(d, r, grid[:, [0, -1]]).transpose(0, 1, 3, 2)
    core, dim = common(now, age, route[:, 1], fields[:, :, 0] & live, arena)
    z["exact"] = core[:, :dim]
    # Current inventory, HP and availability remain fixed in both geometry conditions.
    valid = active[:, :, None] & active[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)

    def spatial(g, path, permute):
        status_c4, where = objective(live, path, age, fields)
        _, actual = common(now, age, path, fields[:, :, 0] & live, arena)
        site = common(now, age, path, fields[:, :, 0] & live, arena)[0][:, actual:]
        if permute:
            swap = np.where(active, rotate(active), np.arange(10))
            g = g[np.arange(n)[:, None, None], swap[:, :, None], swap[:, None, :]]
        view = g[..., 3] * valid
        aim = g[..., 6] * valid
        tight = g[..., 7] * valid
        hp = pos[:, :, 5] / 100
        ready = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0)
        danger = (0.25 + 0.75 * ready[:, :, None]) * (0.1 * view + 0.7 * aim + 0.2 * tight)
        peak = danger.max(1)
        cross = danger.sum(1) - peak
        weak = (danger * (1 - danger.transpose(0, 2, 1))).max(1)
        hotspot = peak * (1 - hp)
        aimed = peak * hits[:, :, 0]
        unsupported = peak * (1 - danger.max(2))
        risk = np.stack(
            [
                peak,
                cross,
                weak,
                hotspot,
                aimed,
                unsupported,
                view.max(1),
                tight.max(1),
                danger.max(2),
                hits[:, :, 4] * peak,
                hits[:, :, 5] * peak,
            ],
            axis=-1,
        )
        return np.c_[
            status,
            np.c_[site, status_c4, where] * z["side"][:, None],
            pool(risk),
            risk.reshape(n, 2, 5, -1).max(2).reshape(n, -1),
        ]

    raw = dict(
        stock=status,
        stale=spatial(t["geom"][:, 3], route[:, 0], False),
        fresh=spatial(observed, route[:, 1], False),
        wrong=spatial(observed, route[:, 1], True),
    )
    loss = (t["dt"] > 64) & (t["dt"] <= 192)
    target = loss.reshape(n, 2, 5).any(2)
    np.testing.assert_array_equal(active[ongoing], t["dt"][ongoing] > 64)
    return raw, target, count


def scenarios(count, flags):
    left, right = flags.T.astype(float)
    l, r = count.T
    return np.c_[
        4 * (right - left),
        2 * (left + right),
        3 * left * right,
        5 * ((right * (r == 1)) - (left * (l == 1))),
        4 * (right / r - left / l),
        2 * (right - left) / np.minimum(l, r),
    ]


def panel(z, s, raw, target, count, ongoing):
    t, d, r, y = z["t"], z["d"], z["r"], z["y"]
    n = len(r)
    with np.load(OUT / f"bayberryvalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        pred = {"impact": f["certain"]}
    for key in [*raw, "plain", "path", "reverse", "gate", "mix", "prior"]:
        pred[key] = np.full(n, np.nan)
    weights = np.zeros((n, 4))
    # Death after +64 is a training target. No held losses enter inference.
    extra = scenarios(count, target)
    grid = np.stack([scenarios(count, np.tile([k % 2, k // 2], (n, 1))) for k in range(4)], axis=1)
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        np.testing.assert_array_equal(tr[r], a[j])
        np.testing.assert_array_equal(te[r], b[j])
        u, v = a[j] & ongoing, b[j] & ongoing
        prior = offset(z, tr, False)
        pred["prior"][v] = expit(prior[v])
        for key in ("stock", "stale", "wrong", "fresh"):
            x = intercept(design(raw[key], u))
            beta = fit(x[u], y[u], 300, prior[u])
            pred[key][v] = expit(prior[v] + x[v] @ beta)

        def head(ix, out, x=x, v=v):
            return expit(x[v] @ fit(x[ix], out[ix].astype(float), 300))

        left, right = target.T
        p = head(u, left)
        q = head(u & ~left, right)
        h = head(u & left, right)
        other = head(u, right)
        w = np.c_[(1 - p) * (1 - q), p * (1 - h), (1 - p) * q, p * h]
        independent = np.c_[(1 - p) * (1 - other), p * (1 - other), (1 - p) * other, p * other]
        weights[v] = w
        beta = fit(np.c_[x[u], extra[u]], y[u], 300, prior[u])
        m = x.shape[1]
        prices = expit((prior[v] + x[v] @ beta[:m])[:, None] + grid[v] @ beta[m:])
        pred["plain"][v] = (prices * independent).sum(1)
        pred["path"][v] = (prices * w).sum(1)
        confidence = np.square(w).sum(1)
        for name, fraction in [("gate", confidence), ("reverse", 1 - confidence), ("mix", 0.5)]:
            pred[name][v] = pred["fresh"][v] + fraction * (pred["path"][v] - pred["fresh"][v])
    assert all(np.isfinite(p[ongoing]).all() for p in pred.values())
    np.testing.assert_allclose(weights[ongoing].sum(1), 1)
    return pred, weights


def main():
    z = setup()
    data = inputs64(z)
    grid, fields, ongoing, planted, missing = data
    r, t, y = z["r"], z["t"], z["y"]
    k = np.arange(len(r))
    print("ongoing planted missing", ongoing.sum(), (planted & ongoing).sum(), missing.sum(), flush=True)
    raw, target, count = prepare(z, *data[:-1])
    original = first(r, t["clock"], -k)
    frame = z["d"].iloc[r].reset_index(drop=True)
    quiet = (grid[:, 0, :, 5] == grid[:, -1, :, 5]).all(1)
    same = ((grid[:, 0, :, 5] > 0) == (grid[:, -1, :, 5] > 0)).all(1)
    scopes = dict(
        open=k[ongoing],
        first=original[ongoing[original]],
        no_loss=k[ongoing & same],
        unchanged_hp=k[ongoing & quiet],
        new_loss=k[ongoing & ~same],
        full=k,
    )
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        pred, w = panel(z, s, raw, target, count, ongoing)
        np.savez(
            OUT / f"camelliavalue-{s}-local.npz", r=r, e=t["e"], open=ongoing, clock=t["clock"] + 64, law=w, **pred
        )
        for name, ix in scopes.items():
            tests = [("stale", "fresh"), ("wrong", "fresh"), ("stock", "fresh"), ("fresh", "path"), ("fresh", "mix")]
            if name in ("open", "first"):
                tests.extend(
                    [
                        ("impact", "stock"),
                        ("impact", "fresh"),
                        ("prior", "fresh"),
                        ("plain", "path"),
                        ("gate", "reverse"),
                        ("mix", "reverse"),
                    ]
                )
            bank = {k: np.where(ongoing[ix], p[ix], y[ix]) for k, p in pred.items()}
            evaluate(
                rows, s, "plus64", name, frame.iloc[ix].reset_index(drop=True), y[ix], bank, tests, np.ones(len(ix))
            )
            for row in rows[-len(tests) :]:
                if name == "open" or row["ref"] == "stale":
                    print(
                        s,
                        name,
                        len(ix),
                        row["ref"],
                        row["model"],
                        *(round(row[key], 7) for key in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
        if s == "strict":
            for sign in [-1, 1]:
                i = np.argmax(np.where(ongoing & same, sign * (pred["fresh"] - pred["stale"]), -np.inf))
                print(
                    "case",
                    t["e"][i],
                    r[i],
                    t["clock"][i],
                    frame["map"].iloc[i],
                    int(t["i"][i]),
                    int(t["j"][i]),
                    pred["stale"][i],
                    pred["fresh"][i],
                    y[i],
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "camelliavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
