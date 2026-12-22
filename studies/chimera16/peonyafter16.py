"""Peony. Who hits the trader after the kill?

Retrospective diagnostic. Condition forecasts at the original death
on the named player actually trading as their first gun kill in the
next three seconds. Never supply the actual time to a model. Compute
the conditional distribution by integrating over both possible trade
windows. Evaluate prospective alarms separately in peonydeck16.

Primary on quiet actual traders, assess subsequent damage by anyone
else using conditional Chase versus Flat (no individual source scores).
Also compare collapsed outcomes for a certain name and role, with and
without a counterhit. Conditional controls equalize the source identity
at fixed outcome and timing or redistribute it proportional to Orchid's
chance of receiving a first contact from each remaining opponent.
The latter refers to first exchange after the pause before conditioning
and can occur even before the trade. For ranking compare the opponent
closest to the trader, closest to the initial killer, and best aligned
with the trader. Geometry is current spectator information only.
"""

import numpy as np
import orchidscore16 as orchid
import pandas as pd
from peonyscore16 import MAIN, OUT, SPLITS, TEST, bootstrap, development, load, masks, read, targets, unpack


def score(q, y):
    return (q * q).sum(1) + 1 - 2 * q[np.arange(len(y)), y]


def normalize(q):
    return q / q.sum(1, keepdims=True).clip(min=1.0e-25)


def panel(z, t, s, d, rows):
    keys = MAIN + (TEST if s == "strict" else ())
    i, p, _ = read(z, s, "chase")
    hero = z["i"][i]
    pools = masks(z, t, i)
    trader = t["valid"][i] & (t["mark"][i] == hero[:, None]) & pools["all"]
    assert trader.sum(1).max() == 1
    ix, b = np.where(trader)
    a = i[ix]
    h = hero[ix]
    other = 5 * (h[:, None] // 5) + np.arange(5)
    ok = z["live"][a[:, None], other] & (other != h[:, None])
    answer = t["answer"][a, b]
    y = t["state"][a, b]
    hit = answer < 10
    dead = t["death"][a, b] <= 320
    source = np.where(hit, answer % 5, 5)
    n = len(a)
    assert ok[np.arange(n)[hit], source[hit]].all()
    v, alt, _ = orchid.read(z, s, "flow")
    np.testing.assert_array_equal(v, i)
    before = orchid.unpack(z, i, alt)[0][ix, b][:, :, :, 1:].sum((2, 3, 4))
    old = normalize(before * ok)
    pool = {}
    for key in keys:
        if key != "chase":
            _, p, _ = read(z, s, key)
        q = unpack(z, i, p)[1][ix, b].sum(1).astype(float)
        pool[key] = normalize(q)
    keep = pool["chase"]
    for key, weights in [("uniform", normalize(ok.astype(float))), ("initial", old)]:
        part = keep[:, :20].reshape(n, 5, 4).sum(1)
        mass = weights[:, :, None] * part[:, None]
        pool[key] = np.c_[mass.reshape(n, 20), keep[:, 20:]]
    now = z["x"][a, 1]
    u = np.arange(n)
    rivals = now[u[:, None], other]
    direction = now[u, b, None, :3] - rivals[:, :, :3]
    gap = np.linalg.norm(direction, axis=2)
    yaw, pitch = np.deg2rad(rivals[:, :, 3:5]).transpose(2, 0, 1)
    look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    align = (direction * look).sum(2) / gap.clip(1)
    nearest = -np.linalg.norm(now[u, h, None, :3] - rivals[:, :, :3], axis=2)
    raw = {"nearest": -gap, "partner": nearest, "aim": align}
    data = {}
    for key, q in pool.items():
        np.testing.assert_allclose(q.sum(1), 1.0, atol=1.0e-6)
        mass = q[:, :20].reshape(n, 5, 4)
        prob = mass.sum((1, 2))
        loss = mass[:, :, 1::2].sum((1, 2)) + q[:, 22]
        who = mass.sum(2)
        assert not who[~ok].any()
        right = (who.argmax(1) == source) & hit
        data[key] = dict(
            full=score(q, y),
            hit=(prob - hit) ** 2,
            dead=(loss - dead) ** 2,
            name=score(np.c_[who, 1 - prob], source),
            miss=1.0 - right,
            chance=prob,
            death=loss,
            right=right,
        )
    for key, q in raw.items():
        right = (np.where(ok, q, -np.inf).argmax(1) == source) & hit
        data[key] = dict(right=right, miss=1.0 - right)
    quiet = pools["quiet"][ix, b]
    late = t["lag"][a, b] >= 64
    groups = dict(
        quiet=quiet,
        all=np.ones(n, bool),
        late=quiet & late,
        early=quiet & ~late,
        active=~quiet,
        multiple=quiet & (ok.sum(1) >= 2),
        hidden=quiet & pools["hidden"][ix, b],
    )
    for scope, mask in groups.items():
        stat = bootstrap(d, z["r"][a[mask]])
        for key, ref in data.items():
            if key == "chase":
                continue
            if scope not in ("quiet", "all") and key in TEST:
                continue
            for target in ("full", "hit", "dead", "name", "miss"):
                if target not in ref:
                    continue
                if key in ("uniform", "initial") and target in ("hit", "dead"):
                    continue
                base = ref[target][mask]
                val = data["chase"][target][mask]

                def value(field, mask=mask):
                    return data["chase"][field][mask].mean()

                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=key,
                        task=target,
                        n=mask.sum(),
                        hits=hit[mask].sum(),
                        losses=dead[mask].sum(),
                        hit_mean=value("chance"),
                        death_mean=value("death"),
                        named=data["chase"]["right"][mask].sum(),
                        other=ref["right"][mask].sum(),
                        base=base.mean(),
                        score=val.mean(),
                        **stat(base - val),
                    )
                )


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        panel(z, t, s, d, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "peonyafter.csv", index=False, float_format="%.10f")
    print(df.query("scope=='quiet' and task=='hit' and ref=='flat'").to_string(index=False))


if __name__ == "__main__":
    main()
