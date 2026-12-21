"""First named-pair call per round and a local spectator review deck.

Select the highest-probability T/CT pair, then the likelier direction
within that pair. A first tick tie credits all correct names for the
call audit. For proper scoring edgejoint16 splits the mass instead.
Lead time is retrospective time to the first firearm hit by either
side and is measured only on hits for the named pair.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from edgepick16 import read, sides
from firstrike16 import I, J
from history16 import OUT, development
from leanwarn16 import bounds, first


def rankings(p):
    a, b = sides(p[:, :50])
    q = a + b
    k = q.argmax(1)
    i = np.arange(len(k))
    pos = a[i, k] >= b[i, k]
    edge = np.where(pos, k, 25 + 5 * (k % 5) + k // 5)
    return k, q[i, k], edge, p[i, edge]


def main():
    d, h, _, _ = development()
    z, t = read()
    r = z["r"]
    sec = d.seconds.to_numpy()[r]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = d.series.to_numpy()[r]
    hidden = ~z["state"][:, :, 13].any(1)
    quiet = ~z["cue"][:, :, 2].any(1)
    y = sum(sides(t["y"]))
    with np.load(OUT / "edgejoint-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        bank = {k: f[k] for k in ("full", "velocity")}
    ref, _, alt, _ = rankings(bank["velocity"])
    cases = []
    answers = []
    rows = []
    with np.load(OUT / "edgevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(f["full"], bank["full"])
        win = f["edge"]
    for model, prob in bank.items():
        k, q, edge, confidence = rankings(prob)
        a = np.arange(len(r))
        target = y[a, k] > 0
        for name, m in dict(all=r >= 0, hidden=hidden, quiet=quiet, both=hidden & quiet).items():
            for threshold in [0.15, 0.25, 0.4, 0.6]:
                ids = first(m & (q >= threshold), rd, sec)
                if not len(ids):
                    continue
                hits = target[ids]
                order = t["top"][ids, edge[ids]]
                assert not (order & ~hits).any()
                lead = t["first"][ids[hits]] / 64
                lo, hi = bounds(hits, series[ids])
                rows.append(
                    dict(
                        model=model,
                        scope=name,
                        cut=threshold,
                        n=len(ids),
                        rounds=np.unique(rd[m]).size,
                        hits=hits.sum(),
                        misses=(~hits).sum(),
                        rate=hits.mean(),
                        mean=q[ids].mean(),
                        low=lo,
                        high=hi,
                        directed=order.sum(),
                        direct_mean=confidence[ids].mean(),
                        other=((t["first"][ids] <= 192) & ~hits).sum(),
                        no_hit=(t["first"][ids] > 192).sum(),
                        ties=(t["top"][ids].sum(1) > 1).sum(),
                        lead1=(lead >= 1).sum(),
                        lead2=(lead >= 2).sum(),
                        median=np.median(lead) if len(lead) else None,
                        ref_hits=(y[ids, ref[ids]] > 0).sum(),
                        ref_directed=t["top"][ids, alt[ids]].sum(),
                    )
                )
                if model != "full" or threshold != 0.25 or name not in ("all", "both"):
                    continue
                for c in ids[np.argsort(-q[ids], kind="stable")]:
                    f = d.iloc[r[c]]
                    j = k[c]
                    other = 25 + 5 * (j % 5) + j // 5
                    actors = []
                    for e in [j, other]:
                        s = z["state"][c, e]
                        actors.append(
                            dict(
                                slot=int(I[e]),
                                ready=bool(s[16]),
                                hp=round(float(s[18] * 100)),
                                speed=round(float(s[22] * 125)),
                                sight=bool(s[9]),
                                line=bool(s[13]),
                                side=bool(z["side"][c, e, 0]),
                                move=bool(z["forward"][c, e, 0]),
                                step=bool(z["cue"][c, e, 9]),
                                shot=bool(z["cue"][c, e, 1]),
                                gun=bool(z["cue"][c, e, 0]),
                                mass=float(prob[c, e]),
                            )
                        )
                    cases.append(
                        dict(
                            mode=int(name == "both"),
                            match=" vs ".join(v.upper() for v in f.pair.split("|")),
                            map=f["map"].title(),
                            rnd=int(f["round"]),
                            sec=int(sec[c]),
                            actors=actors,
                            forecast=float(q[c]),
                            attack=int(I[edge[c]]),
                            base=float(bank["velocity"][c, j] + bank["velocity"][c, other]),
                            blank=float(prob[c, 50]),
                            win=float(win[c]),
                        )
                    )
                    firsts = np.flatnonzero(t["top"][c])
                    answers.append(
                        dict(
                            hit=bool(target[c]),
                            exact=bool(t["top"][c, edge[c]]),
                            a=I[firsts].tolist(),
                            b=J[firsts].tolist(),
                            tick=int(t["first"][c]),
                            won=bool(f.win),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "edgecall.csv", index=False)
    print(df.query("model=='full' and cut==.25").to_string(index=False))
    for mode in (0, 1):
        for hit in (True, False):
            i = next(i for i, c in enumerate(cases) if c["mode"] == mode and answers[i]["hit"] == hit)
            print(cases[i], answers[i])
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__EDGES__") == 1
    payload = json.dumps([cases, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    path = OUT / "dueldesk_local"
    path.mkdir(exist_ok=True)
    (path / "matchup.html").write_text(template.replace("__EDGES__", payload))


if __name__ == "__main__":
    main()
