"""Magnolia. Test safe returns and role assignments.

Use the same two-second clock as Jasmine Credit. Safe requires the
credited shooter to survive to the deadline, even if little time
remains after the shot. Earlier events are misses in delayed tasks.
Role labels ALWAYS require a named opposing gun death of the focal
player. Assignments can be rotated among living opponents or
equalized while preserving the trained probabilities summed across
that side. Evaluate the original killer and all other live players.
Bootstrap entire development series with predictions fixed.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from heatherscore16 import bootstrap, development, first
from jasminescore16 import BITS, score
from jasminescore16 import read as old
from magnolianet16 import MAIN, OUT, SPLITS, TEST, K, V, load, path, targets

EVENTS = ("survive", "hit", "hurt", "fire", "fell")


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        q = f["pred"].astype(float)
    cause, safe = q[:, :220].reshape(-1, 2, 10, 11).transpose(1, 0, 2, 3)
    p = dict(cause=cause[:, :, :10], safe=safe[:, :, :10], events=q[:, 220:-1].reshape(-1, 10, 5, 5), win=q[:, -1])
    return i, p


def credit(z, s, i):
    j, p = old(z, s, "credit")
    np.testing.assert_array_equal(i, j)
    a = p["joint"][:, :, :, :10].reshape(-1, 10, 32, 2, 5).astype(float)
    return dict(
        cause=a.sum(2).reshape(-1, 10, 10),
        safe=(a * (1 - BITS)[None, None, :, None, :]).sum(2).reshape(-1, 10, 10),
        win=p["win"],
    )


def reassign(z, i, p, kind):
    live = z["live"][i]
    valid = (live[:, V] & live[:, K]).reshape(-1, 10, 5)
    who = rotate(live)[:, K].reshape(-1, 10, 5) % 5

    def change(a):
        if kind == "rotate":
            q = np.take_along_axis(a, who[:, :, :, None], 2)
        else:
            q = a.sum(2, keepdims=True) / valid.sum(2, keepdims=True)[:, :, :, None].clip(1)
        q = q * valid[:, :, :, None]
        np.testing.assert_allclose(q.sum(2), a.sum(2), atol=1.0e-6)
        return q

    out = {"win": p["win"]}
    for k in ("cause", "safe"):
        a = p[k].reshape(-1, 10, 2, 5).swapaxes(2, 3)
        out[k] = change(a).swapaxes(2, 3).reshape(-1, 10, 10)
    out["events"] = change(p["events"])
    return out


def grade(z, i, truth, p):
    tag, short, actual = [a[i] for a in truth]
    b = np.arange(len(i))
    hero = z["i"][i]
    live = z["live"][i]
    other = live & (hero[:, None] != np.arange(10))
    mask = (live[:, V] & live[:, K]).reshape(-1, 10, 5)
    out = {}

    def add(name, x):
        out[name] = x[b, hero]
        out["other_" + name] = (x * other).sum(1) / other.sum(1)

    add("safe", score(p["safe"], short))
    add("source", score(p["cause"], tag))
    add("late", score(p["safe"][:, :, 5:], np.where(short >= 5, short - 5, 5)))
    add("early", score(p["safe"][:, :, :5], short.clip(max=5)))
    add("any", (p["cause"].sum(2) - (tag < 10)) ** 2)
    add("any_safe", (p["safe"].sum(2) - (short < 10)) ** 2)
    add("any_late", (p["safe"][:, :, 5:].sum(2) - ((short >= 5) & (short < 10))) ** 2)
    out["win"] = (p["win"] - z["frame"].win.to_numpy()[i]) ** 2
    if "events" in p:
        loss = (p["events"] - actual) ** 2
        ev = (loss * mask[:, :, :, None]).sum(2) / mask.sum(2)[:, :, None].clip(1)
        for j, k in enumerate(EVENTS):
            add(k, ev[:, :, j])
    return out


def panels(z, i):
    b = np.arange(len(i))
    h = z["i"][i]
    line = z["geom"][i, 1, :, :, 3]
    live = z["live"][i]
    opp = live & (np.arange(10) // 5 != h[:, None] // 5)
    seen = (line[b, :, h] > 0) & opp
    hurt = z["packets"][i, :, :, 3].any(2)
    shots = z["packets"][i, :, :, 0].any(2)
    before = (opp.sum(1) > 1) & ~seen.any(1)
    return dict(
        all=b,
        first=b[first(z["r"][i], z["tick"][i], -i)],
        post=b[z["plant"][i]],
        hidden=b[before],
        open=b[seen.any(1)],
        quiet=b[before & ~((hurt | shots) & opp).any(1)],
    )


def compare(d, z, i, s, pool, tests, rows):
    for scope, b in panels(z, i).items():
        if len(b) < 20:
            continue
        stat = bootstrap(d, z["r"][i[b]])
        for key, ref in tests:
            for task, value in pool[key].items():
                if task not in pool[ref]:
                    continue
                if scope != "all" and (
                    ref in TEST or task not in ("safe", "other_safe", "late", "survive", "fire", "win")
                ):
                    continue
                old = pool[ref][task][b]
                new = value[b]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(b),
                        base=old.mean(),
                        score=new.mean(),
                        **stat(old - new),
                    )
                )
                if task == "safe" and scope == "all":
                    print(s, key, ref, old.mean(), new.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z, _ = load()
    d = development()[0]
    truth = targets(z)
    rows = []
    for s in SPLITS:
        controls = TEST if s == "strict" else ()
        pool = {}
        for k in MAIN + controls:
            i, p = read(z, s, k)
            pool[k] = grade(z, i, truth, p)
            if k == "bound":
                for ref in ("rotate", "equal"):
                    pool[ref] = grade(z, i, truth, reassign(z, i, p, ref))
        pool["credit"] = grade(z, i, truth, credit(z, s, i))
        tests = [("bound", k) for k in ("direct", "credit", "detached", "equal", "rotate") + controls]
        compare(d, z, i, s, pool, tests, rows)
    pd.DataFrame(rows).to_csv(OUT / "magnoliascore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
