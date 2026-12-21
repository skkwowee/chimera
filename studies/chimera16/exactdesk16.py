"""Local opening desk and uncertainty audit for the common map exclusion.

One clip per intact 5v4 at +32 ticks. Inputs only show information
available through that tick. Keep the answer key separate until reveal.
Score gains by resampling matches, events and maps with fixed predictions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from exactrole16 import read
from fusedesk16 import footprint
from history16 import OUT, development, load_forecasts


def score(d, r, y, p):
    rows = []
    frame = d.iloc[r]
    for group in ("series", "event", "map"):
        g = pd.factorize(frame[group])[0]
        n = g.max() + 1
        size = np.bincount(g)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=10000)
        for ref in ("base", "plain_space", "chain"):
            diff = (p[ref] - y) ** 2 - (p["space"] - y) ** 2
            v = np.bincount(g, diff)
            for equal in (True, False):
                num, den = (v / size, np.ones(n)) if equal else (v, size)
                gain = num.sum() / den.sum()
                sample = draws @ num / (draws @ den)
                lo, hi = np.quantile(sample, [0.025, 0.975])
                without = (num.sum() - num) / (den.sum() - den)
                rows.append(
                    dict(
                        group=group,
                        equal=equal,
                        ref=ref,
                        units=n,
                        positive=(v > 0).sum(),
                        gain=gain,
                        low=lo,
                        high=hi,
                        worst_omission=without.min(),
                        best_omission=without.max(),
                    )
                )
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    subset = t["age"] == 32
    r, g, k, v, tick = [t[z][subset] for z in ("r", "g", "k", "v", "tick")]
    with np.load(OUT / "exactmix-map-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        p = {key: z[key] for key in ("base", "chain", "space", "plain_space")}
    with np.load(OUT / "exactbridge-map-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        probs = z["p"]
        np.testing.assert_allclose(probs[:, 9], p["chain"], atol=1e-6)
    with np.load(OUT / "exactspace-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"][subset], z["tick"][subset]])
        attack, defense = z["projected_t"][subset], z["projected_ct"][subset]
    with np.load(OUT / "exactgrid-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"][g], z["tick"][g]])
        x = z["x"][g]
        np.testing.assert_array_equal(x[:, 9], t["now"][subset])
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    y = d.win.to_numpy(int)[r] == (k < 5)
    rows = score(d, r, y, p)
    cards = []
    answers = []
    net = np.zeros(len(r), int)
    for i, anchor in enumerate(r):
        f = d.iloc[anchor]
        lo, hi = np.searchsorted(log[:, 0], [anchor, anchor + 1])
        ep = log[lo:hi].copy()
        ep[:, 1] -= tick[i]
        seq = ep[(ep[:, 1] > 32) & (ep[:, 1] <= 320) & (ep[:, 5] == 1)]
        net[i] = np.where(seq[:, 3] // 5 == k[i] // 5, -1, 1).sum()
        cues = t["cues"][subset][i, 0]
        cards.append(
            dict(
                tick=int(tick[i]),
                round=int(f["round"]),
                map=f["map"],
                match=" vs ".join(b.replace("-", " ").upper() for b in f.pair.split("|")),
                core=bool(anchor < n),
                clock=round(float(t["clock"][subset][i]), 1),
                who=int(k[i]),
                lost=int(v[i]),
                xyz=np.rint(x[i, 5, v[i], :3]).astype(int).tolist(),
                pose=np.rint(x[i, [6, 9], :, :6]).astype(int).tolist(),
                fire=np.flatnonzero(cues[:, 0]).tolist(),
                step=np.flatnonzero(cues[:, 1]).tolist(),
                attack=attack[i].round(3).tolist(),
                defense=defense[i].round(3).tolist(),
                roles=probs[i, :5].tolist(),
                lead=probs[i, 5:8].tolist(),
                win=float(p["space"][i]),
                base=float(p["base"][i]),
                plant=bool(x[i, 9, :, 13].any()),
            )
        )
        answers.append(dict(net=int(net[i]), won=bool(y[i]), deaths=seq[:, [1, 2, 3, 4]].tolist()))
    np.testing.assert_array_equal(
        net, ((t["dying"][subset] <= 320) * np.where(k[:, None] // 5 == np.arange(10) // 5, -1, 1)).sum(1)
    )
    for name, m in (("all", r >= 0), ("core", r < n), ("extra", r >= n)):
        for cutoff in (0.65, 0.75, 0.85):
            q = m & (p["space"] >= cutoff)
            rows.append(
                dict(
                    group=name,
                    ref="opening_win",
                    cut=cutoff,
                    units=m.sum(),
                    calls=q.sum(),
                    hits=y[q].sum(),
                    misses=(~y[q]).sum(),
                    forecast=p["space"][q].mean(),
                    actual=y[q].mean(),
                )
            )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactdesk.csv", index=False)
    print(report.round(5).to_string(index=False))
    areas = {m: footprint(m) for m in sorted(d["map"].unique())}
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__OPEN_DATA__") == 1
    payload = json.dumps(
        dict(cards=cards, answers=answers, areas=areas), separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    dst = OUT / "dueldesk_local" / "opening.html"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(template.replace("__OPEN_DATA__", payload), encoding="utf-8")
    print(dst, len(cards))


if __name__ == "__main__":
    main()
