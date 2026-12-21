"""Held development scoring at +8 after a fresh preplant injury.

First5 is the prespecified earliest eligible five-on-five observation
per round. Include rounds with no later casualty. Ties use row order.
First uses any live counts. Balanced and All permit repeated clocks.
Sudden counts deaths within 32 ticks. Contact with the attacker can
be a hit dealt or received. The auxiliary helper outcomes average
over all living members of the injured side, including the victim.
For the first six outcomes each update averages its living slots.
Ties for first casualty are broken as in Balsabank.

Pair is a 52-way Brier including the 50 possible killer-victim links,
no death and unknown author. Models must allocate any next death to
an opposing live killer, so the unknown class gets probability zero.
Joint retains timing as well, with 102 classes. Actor allocates
uniformly over living opponents conditional on victim. Start scores
only victim, time and no death, ignoring the identity of the attacker.
End is no further casualty or the three possible net balance signs
when casualties occur. Score multiclass tasks by summed errors.
Positive gains favor Edge. Paired intervals resample whole series
with predictions fixed. No independent evaluation data used.
"""

import numpy as np
import pandas as pd
from balsabank16 import BANK, TASK
from balsanet16 import MAIN, SPLITS, TEST, path
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from teakscore16 import expand


def decode(p, links, unknown):
    n = len(links)
    p["pair"] = np.c_[links.sum(2).reshape(n, -1), p["start"][:, -1], unknown]
    p["joint"] = np.c_[links.reshape(n, -1), p["start"][:, -1], unknown]
    p["sudden"] = p["start"][:, :20:2].sum(1)
    for name in ("pair", "joint"):
        np.testing.assert_allclose(p[name].sum(1), 1, atol=1e-6)
    return p


def actual(t):
    n = len(t["r"])
    start = t["start"]
    author = t["author"]
    y = expand(t["won"], np.eye(21)[start], np.eye(4)[t["outcome"]], t["targets"])
    known = author >= 0
    link = np.zeros((n, 20, 5))
    link[known, start[known], author[known]] = 1
    return decode(y, link.reshape(n, 10, 2, 5), (start != 20) & ~known)


def read(t, s, key):
    with np.load(path(s, key)) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z = f["pred"].astype(float)
    if z.shape[1] == 1:
        return dict(win=z[:, 0])
    y = expand(z[:, 0], z[:, 1:22], z[:, 22:26], z[:, 26:146].reshape(-1, 10, len(TASK)))
    link = z[:, 146:].reshape(-1, 10, 2, 5)
    opp = np.repeat(t["live"].reshape(-1, 2, 5)[:, ::-1], 5, 1)
    np.testing.assert_allclose(link.sum(3).reshape(-1, 20), y["start"][:, :20], atol=1e-6)
    assert not (link * (~opp)[:, :, None, :]).any()
    return decode(y, link, np.zeros(len(z)))


def scopes(t):
    r = t["r"]
    k = np.arange(len(r))
    sub = k[t["full"]]

    def chosen(x):
        ii = x[first(r[x], t["clock"][x], -x)]
        assert len(ii) == len(np.unique(r[x]))
        return ii

    num = t["live"].reshape(-1, 2, 5).sum(-1)
    return dict(
        first5=chosen(sub),
        all=k,
        first=chosen(k),
        full=sub,
        balanced=k[num[:, 0] == num[:, 1]],
        hurt_alive=k[(t["victim"] & t["live"]).any(1)],
        hurt_dead=k[~(t["victim"] & t["live"]).any(1)],
    )


def cost(t, y, p, goal):
    err = (p[goal] - y[goal]) ** 2
    if goal in TASK:
        mask = t["live"].copy()
        if goal in TASK[6:]:
            mask[:, 5:] = False
        return (err * mask).sum(1) / mask.sum(1)
    if err.ndim == 2:
        return err.sum(1)
    return err


def score(t, d, rows, s):
    r = t["r"]
    y = actual(t)
    keys = MAIN + (TEST if s == "strict" else ())
    # Store only per-row losses and one copy of the main forecasts.
    sc = scopes(t)
    diff = {}
    for m in keys:
        b = read(t, s, m)
        if m == "edge":
            base = b
        diff[m] = {k: cost(t, y, b, k) for k in b}
        for name in ("first5", "all", "first", "balanced"):
            x = sc[name]
            v = b["win"][x]
            target = t["won"][x]
            err = np.bincount((10 * v).astype(int).clip(max=9), v - target)
            nll = -np.log(np.where(target, v, 1 - v).clip(1e-7, 1))
            rows.append(
                dict(
                    split=s,
                    scope=name,
                    task="cal",
                    model=m,
                    n=len(x),
                    base=target.mean(),
                    score=v.mean(),
                    ece=abs(err).sum() / len(x),
                    nll=nll.mean(),
                    accuracy=((v >= 0.5) == target).mean(),
                )
            )
        if s == "strict" and m == "roster":
            roster = b["win"]
    for name, x in sc.items():
        boot = bootstrap(d, r[x])
        for goal in y:
            if name not in ("first5", "all") and goal not in ("win", "start", "end", "pair", "trade"):
                continue
            for ref in keys[1:]:
                if goal not in diff[ref]:
                    continue
                if name not in ("first5", "all") and ref not in MAIN:
                    continue
                a, b = diff[ref][goal][x], diff["edge"][goal][x]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        ref=ref,
                        model="edge",
                        n=len(x),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )
        if s != "strict":
            continue
        for end in range(4):
            ix = x[t["outcome"][x] == end]
            rows.append(
                dict(
                    split=s,
                    scope=name,
                    task="outcome",
                    model=str(end),
                    n=len(ix),
                    rate=len(ix) / len(x),
                    score=base["end"][x, end].mean(),
                    observed=t["won"][ix].mean(),
                )
            )
        for key in ("start", "pair", "joint"):
            pred = base[key][x]
            label = y[key][x]
            # Rank only the events, excluding the unknown and no-event outcomes.
            c = 20 if key == "start" else pred.shape[1] - 2
            k = pred[:, :c].argmax(1)
            good = label[np.arange(len(k)), k]
            inc = t["delay"][x] < 999
            rows.append(
                dict(
                    split=s,
                    scope=name,
                    task="top_" + key,
                    model="edge",
                    n=inc.sum(),
                    hits=good.sum(),
                    rate=good.sum() / inc.sum(),
                    score=pred[np.arange(len(k)), k].mean(),
                    observed=good.mean(),
                    early=(good * (t["delay"][x] > 32)).sum(),
                )
            )
    if s == "strict":
        np.savez(OUT / "balsascore-local.npz", e=t["e"], roster=roster, **base)


def main():
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    rows = []
    for s in SPLITS:
        score(t, d, rows, s)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "balsascore.csv", index=False, float_format="%.9f")
    print(df.query("scope=='first5' and task=='win' and ref=='roster'").to_string(index=False))


if __name__ == "__main__":
    main()
