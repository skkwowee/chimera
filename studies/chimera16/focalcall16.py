"""Offline spectator review of crossfires and likely opening fights.

Keep every wide player-pause, including overlapping exposures. Duel
alerts use the first qualifying preplant row per round for each rule.
The predicted shooter and target must be the first opposing firearm
kill within five seconds. A tied first kill counts as a miss. Conditional
T win estimates describe associations and do not simulate interventions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from focalprice16 import readout
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugecall16 import slot
from strandgrid16 import grid, targets
from volleygrid16 import read


def main():
    d, h = development()[:2]
    g = grid()
    z = readout("strict")
    t = read()
    r = z["r"]
    np.testing.assert_array_equal(r, t["r"])
    live = g["live"]
    sec = d.seconds.to_numpy()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    lag = targets() / 64
    cards = []
    answers = []
    rows = []

    def record(k, mode, p, prompt, note, focus, opponents, ok, outcome):
        row = d.iloc[k]
        origin = h[k, -1, focus, :3]
        yaw = h[k, -1, focus, 3]
        spots = []
        for j in np.flatnonzero(live[k]):
            if j == focus:
                continue
            x, y, dz = h[k, -1, j, :3] - origin
            angle = (np.rad2deg(np.arctan2(y, x)) - yaw + 180) % 360 - 180
            spots.append(
                [slot(j), round(float(angle), 1), round(float(np.hypot(x, y))), round(float(dz)), bool(j in opponents)]
            )
        cards.append(
            dict(
                mode=mode,
                match=" vs ".join(s.upper() for s in row.pair.split("|")),
                map=row["map"].title(),
                rnd=int(row["round"]),
                sec=int(sec[k]),
                t=int(live[k, :5].sum()),
                ct=int(live[k, 5:].sum()),
                prob=float(p),
                question=prompt,
                note=note,
                focus=slot(focus),
                spots=spots,
            )
        )
        answers.append(dict(ok=bool(ok), won=bool(row.win), desc=outcome))

    def summary(mode, cut, ix, prob, hit, lead, ids, eligible):
        success = ix[hit[ix]]
        lo, hi = bounds(hit[ix], d.series.to_numpy()[ids[ix]])
        rows.append(
            dict(
                mode=mode,
                cut=cut,
                eligible=eligible,
                n=len(ix),
                rounds=len(np.unique(rd[ids[ix]])),
                correct=len(success),
                miss=len(ix) - len(success),
                expected=prob[ix].mean(),
                actual=hit[ix].mean(),
                low=lo,
                high=hi,
                median=np.median(lead[success]),
                half=(lead[success] >= 0.5).sum(),
                one=(lead[success] >= 1).sum(),
            )
        )

    with np.load(OUT / "focalcover-local.npz") as f:
        ids, i, j, wide, p = [f[k] for k in ["r", "i", "j", "wide", "prob"]]
    inside = np.flatnonzero(wide)
    risk = lag[ids, j]
    died = (risk > 0) & (risk <= 1)
    summary(0, 0, inside, p, died, risk, ids, len(ids))
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    for u in inside[np.argsort(-p[inside])]:
        k = ids[u]
        victim = j[u]
        primary = i[u]
        rays = h[k, -1, :, :3] - h[k, -1, victim, :3]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True).clip(min=1)
        other = sight[k, :, victim] & (g["state"][k, :, 6] > 0) & (np.arange(10) // 5 != victim // 5)
        deg = np.rad2deg(np.arccos((rays @ rays[primary]).clip(-1, 1)))
        partner = (deg * other).argmax()
        assert other[primary] and deg[partner] >= 59.999
        note = (
            f"{slot(primary)} and {slot(partner)} have possible views with loaded guns, "
            f"{deg[partner]:.0f}° apart in 3D."
        )
        outcome = (
            f"{slot(victim)} fell at +{risk[u]:.2f}s."
            if died[u]
            else f"{slot(victim)} survived the window or round end."
        )
        record(
            k,
            0,
            p[u],
            f"Will {slot(victim)} fall within one second?",
            note,
            victim,
            [primary, partner],
            died[u],
            outcome,
        )
    edge = z["pressure"][:, :50]
    pick = edge.argmax(1)
    top = edge.max(1)
    ok = (pick == t["k"]) & ~t["alt"]
    for mode, mask, chosen in [(1, ~g["hidden"][r], 0.35), (2, g["hidden"][r], 0.20)]:
        for cut in [0.1, 0.15, 0.2, 0.25, 0.35, 0.45, 0.55]:
            ix = first(mask & (top >= cut), rd[r], sec[r])
            if len(ix) < 10 or not ok[ix].any():
                continue
            summary(mode, cut, ix, top, ok, t["lead"] / 64, r, len(np.unique(rd[r[mask]])))
            if cut != chosen:
                continue
            for u in ix[np.argsort(-top[ix])]:
                k = r[u]
                a, b = I[pick[u]], J[pick[u]]
                alt = 5 * b + a % 5
                val = z["values"][u]
                note = (
                    f"T win forecast if {slot(a)} gets that kill {val[pick[u]]:.0%}, "
                    f"if {slot(b)} kills {slot(a)} first {val[alt]:.0%}."
                )
                outcome = "No opposing gun kill in the window."
                if t["alt"][u]:
                    outcome = "Same-tick opening kills."
                elif t["k"][u] >= 0:
                    e = t["k"][u]
                    outcome = f"{slot(I[e])} killed {slot(J[e])} first at +{t['lead'][u] / 64:.2f}s."
                record(
                    k,
                    mode,
                    top[u],
                    f"Will {slot(a)} kill {slot(b)} first within five seconds?",
                    note,
                    b,
                    [a],
                    ok[u],
                    outcome,
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "focalcall.csv", index=False)
    print(df.query("mode==0 or (mode==1 and cut==.35) or (mode==2 and cut==.2)").round(5).to_string(index=False))
    for mode in range(3):
        for good in [True, False]:
            k = next(k for k, c in enumerate(cards) if c["mode"] == mode and answers[k]["ok"] == good)
            print(k, {key: v for key, v in cards[k].items() if key != "spots"}, answers[k])
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    template = Path(__file__).with_suffix(".html").read_text()
    value = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (dest / "focal.html").write_text(template.replace("__DATA__", value))


if __name__ == "__main__":
    main()
