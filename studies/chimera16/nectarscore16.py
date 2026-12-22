"""Nectar. Who starts shooting, when, and who takes the damage?
Primary strict joint Brier on quiet victim teammates. Including
players with no subsequent shots or contact, and short rounds. One
equal weight per clock after averaging eligible players. Late needs
a first shot at or after 64 ticks. Return requires first damage to
the original killer then credit for their gun death. Safe adds living
at +192 ticks or round end, whichever is sooner. Tag is damage to
the original killer followed by a different teammate killing them.
Intervals resample entire series at fixed development predictions.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development, first
from nectarnet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        a = f["pred"]
    return i, a[:, :-1].reshape(-1, 10, 156), a[:, -1]


def masks(z, t, i):
    live = z["live"][i]
    k = z["i"][i]
    own = np.arange(10)[None, :] == k[:, None]
    opposing = (np.arange(10)[None, :] // 5 != k[:, None] // 5) & live
    silent = opposing & ~t["prior"][i].any(2)
    sector = z["geom"][i, 1, :, :, 3]
    hidden = sector[np.arange(len(i)), :, k] == 0
    take = np.flatnonzero(silent.any(1))
    a = np.zeros(len(i), bool)
    a[take[first(z["r"][i[take]], z["tick"][i[take]], -take)]] = True
    return dict(
        quiet=silent,
        first=silent & a[:, None],
        post=silent & z["plant"][i, None],
        hidden=silent & hidden,
        visible=silent & ~hidden,
        active=opposing & ~silent,
        multiple=silent & (silent.sum(1) >= 2)[:, None],
        ally=live & ~opposing & ~own,
        killer=own,
        all=live,
    )


def unpack(z, i, q):
    seq = q[:, :, :155].reshape(-1, 10, 5, 31)
    clock = seq.sum(3)
    law = seq[:, :, :, :30].reshape(-1, 10, 5, 5, 6)
    h = z["i"][i]
    role = law[np.arange(len(i)), :, :, h % 5, :]
    return clock, law, role


def rate(z, t, i, q, win):
    clock, law, role = unpack(z, i, q)
    phase = t["phase"][i]
    code = t["code"][i]
    aim = t["unique"][i]
    status = t["status"][i]
    tag = (t["foe"][i] == z["i"][i, None]) & aim
    late = (phase >= 3) & (phase < 5)

    def cat(x, y):
        return (x * x).sum(2) + 1 - 2 * np.take_along_axis(x, y[:, :, None], axis=2)[:, :, 0]

    def loss(x, y):
        return cat(np.concatenate([x, 1 - x.sum(2, keepdims=True)], 2), y)

    alive = status % 2 == 0
    finish = status >= 4
    hit = law.sum((2, 4))
    labels = dict(
        full=cat(q, code),
        time=loss(clock, phase),
        target=loss(hit, np.where(aim, t["foe"][i] % 5, 5)),
        outcome=loss(law.sum((2, 3)), np.where(aim, status, 6)),
        first_hp=(hit.sum(2) - aim) ** 2,
        fire=(clock.sum(2) - (phase < 5)) ** 2,
        late=(clock[:, :, 3:].sum(2) - late) ** 2,
        late_hit=(law[:, :, 3:].sum((2, 3, 4)) - (late & aim)) ** 2,
        late_living=(law[:, :, 3:, :, [0, 2, 4]].sum((2, 3, 4)) - (late & aim & alive)) ** 2,
        first_safe=(law[..., 4].sum((2, 3)) - (aim & alive & finish)) ** 2,
        win=np.broadcast_to((win - z["frame"].win.to_numpy(float)[i])[:, None] ** 2, tag.shape),
    )
    labels.update(
        challenge=(role.sum((2, 3)) - tag) ** 2,
        late_challenge=(role[:, :, 3:].sum((2, 3)) - (tag & late)) ** 2,
        trade=(role[..., 4:].sum((2, 3)) - (tag & finish)) ** 2,
        safe=(role[..., 4].sum(2) - (tag & finish & alive)) ** 2,
        late_safe=(role[:, :, 3:, 4].sum(2) - (tag & finish & alive & late)) ** 2,
        tag=(role[..., 2:4].sum((2, 3)) - (tag & (status // 2 == 1))) ** 2,
    )
    return labels


def independent(q):
    a = q[:, :, :155].reshape(-1, 10, 5, 31)
    v = a.sum(3, keepdims=True) * a.sum(2, keepdims=True) / a.sum((2, 3), keepdims=True).clip(1.0e-18)
    np.testing.assert_allclose(v.sum(3), a.sum(3), atol=2.0e-6)
    np.testing.assert_allclose(v.sum(2), a.sum(2), atol=2.0e-6)
    return np.concatenate([v.reshape(-1, 10, 155), q[:, :, -1:]], 2)


def compare(d, z, t, i, s, pool, tests, rows):
    for scope, mask in masks(z, t, i).items():
        b = np.flatnonzero(mask.any(1))
        if len(b) < 20:
            continue
        stat = bootstrap(d, z["r"][i[b]])
        for key, ref in tests:
            for task, x in pool[key].items():
                if scope in ("ally", "killer", "all") and task in (
                    "challenge",
                    "late_challenge",
                    "trade",
                    "safe",
                    "late_safe",
                    "tag",
                ):
                    continue
                if scope != "quiet" and task not in ("full", "time", "late", "late_challenge", "safe", "win"):
                    continue
                if scope not in ("quiet", "active", "hidden") and ref in TEST:
                    continue
                if task not in pool[ref]:
                    continue
                before = pool[ref][task]
                count = mask.sum(1)[b]
                old = (before * mask).sum(1)[b] / count
                new = (x * mask).sum(1)[b] / count
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(b),
                        actors=count.sum(),
                        base=old.mean(),
                        score=new.mean(),
                        **stat(old - new),
                    )
                )
                if scope == "quiet" and task == "full":
                    print(s, key, ref, old.mean(), new.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, win = read(z, s, key)
            pool[key] = rate(z, t, i, q, win)
            if key == "chain":
                pool["product"] = rate(z, t, i, independent(q), win)
        compare(d, z, t, i, s, pool, [("chain", k) for k in keys[1:] + ("product",)], rows)
    pd.DataFrame(rows).to_csv(OUT / "nectarscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
