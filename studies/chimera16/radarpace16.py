"""At every development preplant anchor forecast a plant within twenty seconds.

Use current living players and current carrier assignment even for earlier
movement. Retain missing-carrier rows and order sites by team proximity
when no carrier is recorded. These are spectator features, not evidence of
awareness. The cue window ends before the last half-second movement starts.
A radius-qualified replay step is not proof of hearing. Nearby gunfire uses
a 1,100-unit sensitivity threshold, not an acoustic model. No outcome
selects a forecast row. All Brier scores use equal windows.
"""

import numpy as np
import pandas as pd
from gaplanehold16 import transfer
from gapvoice16 import steps
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def cue_events(h, r, live):
    with np.load(OUT / "demosound-local.npz") as z:
        messages = z["events"][r, -4:, :, 1]
    # Emitter, then listener. Ignore messages at or after lag 32.
    heard = (steps(h, r, messages) > 32).any((1, 2))
    with np.load(OUT / "pastview-local.npz") as z:
        view = z["possible"][r, -5:-2]
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & rival
    visible = (view.any(1) & valid).any(2)
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r, :-1]
    # Counts in 32 tick bins at ages 32..127. Discard the most recent
    # of these bins to avoid including boundary shots at lag 32.
    xyz = h[r, -4:-2, :, :3]
    near = np.linalg.norm(xyz[:, :, :, None] - xyz[:, :, None, :], axis=-1) <= 1100
    gun = ((shots[:, :2, :, None] > 0) & near & valid[:, None]).any((1, 2))
    own = shots[:, :2].sum(1) > 0
    return np.stack([visible, heard, gun, own], axis=2) & live[:, :, None]


def features(d, h):
    r = np.flatnonzero(h[:, -1, 0, 13] == 0)
    assert not h[r, -1, :, 13].any()
    with np.load(OUT / "radargrid-local.npz") as z:
        np.testing.assert_array_equal(z["lags"], [128, 96, 64, 32, 0])
        paths = z["dist"][r]
        live = z["live"][r]
    x = h[r, -1]
    np.testing.assert_array_equal(live, x[:, :, 5] > 0)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :5, 0]
    carrier = np.c_[inv, np.zeros_like(inv)].astype(bool)
    assert (carrier.sum(1) <= 1).all() and (carrier <= live).all()
    held = carrier.any(1)
    peer = peer_index(live)
    k = np.arange(len(r))
    team = live & (np.arange(10)[None, :] < 5)
    ct = live & ~team
    clock = d.seconds.to_numpy()[r] / 100
    roster = [
        (live * stat).reshape(len(x), 2, 5).sum(2) for stat in (np.ones_like(live), x[:, :, 5], x[:, :, 6], x[:, :, 7])
    ]
    state = np.c_[clock, clock**2, np.maximum(clock - 0.95, 0), held, *roster]

    def layout(c, channel=0, at=-1, swap=False):
        raw = paths[:, :, :, :, channel]
        proximity = np.exp(-raw[:, :, at] / 700) * live[:, None]
        priority = np.where(held[:, None], (proximity * c[:, None]).sum(2), (proximity * team[:, None]).sum(2))
        order = (-priority).argsort(1)
        dist = raw[k[:, None], order]
        prox = proximity[k[:, None], order]
        friends = team & ~c

        def group(mask):
            w = prox * mask[:, None]
            return w.sum(2), w.max(2), (w * x[:, None, :, 5]).sum(2)

        attack, lead, hp = group(friends)
        defence, closest, other = group(ct)
        if swap:
            defence, closest, other = [v[:, ::-1] for v in (defence, closest, other)]
        car = (prox * c[:, None]).sum(2)
        meter = (dist[:, :, at] * c[:, None]).sum(2)
        route = np.c_[
            state,
            (c * x[:, :, 5]).sum(1),
            meter,
            car,
            car**2,
            attack,
            lead,
            hp,
            defence,
            closest,
            other,
            car * defence,
            attack * defence,
            car * attack,
            clock[:, None] * car,
        ]

        def movement(ago, end, span):
            v = ((dist[:, :, ago] - dist[:, :, end]) / span).clip(-1, 1) * live[:, None]
            push = (v * c[:, None]).sum(2)
            flank = (v * friends[:, None]).sum(2)
            close = (v * prox * friends[:, None]).sum(2)
            cover = (v * ct[:, None]).sum(2)
            contest = (v * prox * ct[:, None]).sum(2)
            if swap:
                cover, contest = cover[:, ::-1], contest[:, ::-1]
            return np.c_[push, push * car, push * defence, flank, close, cover, contest, push * cover]

        move = np.c_[route, movement(0, -1, 500), movement(-2, -1, 125)]
        old = np.c_[route, movement(0, -2, 375), movement(-3, -2, 125)]
        progress = ((dist[:, 0, -2] - dist[:, 0, -1]) / 125).clip(-1, 1)
        return route, move, old, progress, prox[:, 0]

    route, move, lag, progress, prox = layout(carrier)
    false = np.zeros_like(carrier)
    false[k[:, None], peer] = carrier
    assert (false.sum(1) == held).all()
    forms = dict(
        state=state,
        route=route,
        move=move,
        lag=lag,
        old=layout(carrier, at=-3)[0],
        wrong_carrier=layout(false)[1],
        swap=layout(carrier, swap=True)[1],
        line=layout(carrier, channel=1)[1],
    )
    cues = cue_events(h, r, live)

    def pair(v):
        blocks = [move]
        for mask in (team, ct, carrier):
            active = v & mask[:, :, None]
            blocks.extend([active.sum(1), (active * prox[:, :, None]).sum(1), (active * progress[:, :, None]).sum(1)])
        return np.column_stack(blocks)

    forms["cues"] = pair(cues)
    forms["wrong"] = pair(cues[k[:, None], peer])
    np.testing.assert_array_equal(cues.sum(1), cues[k[:, None], peer].sum(1))
    assert all(np.isfinite(v).all() for v in forms.values())
    return r, held, forms


def predict(d, n, r, forms, y, split):
    test = (r >= n) == (split == "extra")
    pred = {key: np.full(len(r), np.nan) for key in forms}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train, check = np.isin(r, tr), np.isin(r, te)
        if not check.any():
            continue
        assert np.isnan(pred["route"][check]).all()
        for key, x in forms.items():
            sc = StandardScaler().fit(x[train])
            fit = LogisticRegression(C=0.03, max_iter=400).fit(sc.transform(x[train]), y[train])
            assert fit.n_iter_.max() < 400
            pred[key][check] = fit.predict_proba(sc.transform(x[check]))[:, 1]
    assert all(np.array_equal(np.isfinite(v), test) for v in pred.values())
    return test, {key: v[test] for key, v in pred.items()}


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, held, forms = features(d, h)
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    assert (delay > 0).all()
    y = delay <= 20
    records = []
    for split in ("maps", "teams", "extra"):
        test, p = predict(d, n, r, forms, y, split)
        ix = r[test]
        np.savez_compressed(OUT / f"radarpace-{split}-local.npz", r=ix, **p)
        loss = {k: (v - y[test]) ** 2 for k, v in p.items()}
        g = pd.factorize(d.series.iloc[ix])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        nuke = d["map"].to_numpy()[ix] == "nuke"
        for scope, use in dict(all=ix >= 0, held=held[test], missing=~held[test], nuke=nuke, other=~nuke).items():
            if not use.any():
                continue
            group = g[use]
            den = w @ np.bincount(group, minlength=m)
            for model, ref in [
                ("route", "state"),
                ("route", "old"),
                ("move", "route"),
                ("move", "lag"),
                ("move", "wrong_carrier"),
                ("move", "swap"),
                ("move", "line"),
                ("cues", "move"),
                ("cues", "wrong"),
                ("cues", "route"),
            ]:
                delta = loss[ref][use] - loss[model][use]
                total = np.bincount(group, delta, minlength=m)
                draw = (w[den > 0] @ total) / den[den > 0]
                low, high = np.quantile(draw, [0.025, 0.975])
                records.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=use.sum(),
                        plants=y[test][use].sum(),
                        rate=y[test][use].mean(),
                        forecast=p[model][use].mean(),
                        brier=loss[model][use].mean(),
                        baseline=loss[ref][use].mean(),
                        gain=delta.mean(),
                        low=low,
                        high=high,
                        series=np.unique(group).size,
                        improved=(total > 0).sum(),
                    )
                )
        print(split, len(ix), y[test].sum(), flush=True)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "radarpace.csv", index=False)
    print(table.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
