"""Review personal carrier decisions before a C4 selection.

Current holder only. No opposing telemetry on the card. The answer
shows personal events, team completion if any and eventual winner.
All cards are development examples. The four lists overlap.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from northdeck16 import MODES as OLD
from northdeck16 import page as shell

MODES = ["Plant · 50%", "Take damage · 35%", "Fire · 40%", "Death · 30%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("A second to prepare", "Before drawing the C4").replace(
        "Who can cover your next move?", "Who could cover your plant?"
    )
    s = s.replace(
        "+' chance of gun activity with time to prepare'",
        "+' '+['plant yourself','take gun damage before a plant','fire before a plant','die before a plant'][c.mode]",
    )
    s = s.replace(
        "+' any gun activity · '+pct(c.reply)+' damage risk given timely activity'",
        "+' you plant · '+pct(c.reply)+' you take gun damage before a plant'",
    )
    s = s.replace(
        " timely warnings. Median time from the pause to the first personal firearm event on successes was ",
        " matched. Mean '+pct(g.forecast)+'. Median lead to the predicted event on matches was ",
    )
    return (
        s[: s.index("<p>You have had")]
        + """
<p>You have the C4 but have yet to select it at this pause and are outside a plant zone.
Gold marks estimate possible steps in eighths of a second. Missing reports may look like silence.
The demo cannot establish what you heard. The diagram shows only your movement and the
nearest friendly trail. Walls, elevations and the actual route are omitted.</p>
<p>The first second must pass without a plant, your own shot, damage exchanged with opponents,
a kill by you or your death. The forecast covers the ten seconds after pause.
Plant requires you to complete it. The other outcomes must precede any plant.
A teammate planting counts as a miss on your personal plant card.</p>
<p>Each list takes the first qualifying score per round. Lists overlap.
Separate estimates need not add up. Review the misses before drawing conclusions.</p></main>
"""
        + s[s.index("<script>") :]
    )


def main():
    d, h = development()[:2]
    with np.load(OUT / "quayview-local.npz") as f:
        t = dict(f)
    r, j = t["r"], t["c"]
    assert (np.diff(r) > 0).all()
    team = h[r, -1, :5]
    mask = (team[:, :, 5] > 0) & (np.arange(5) != j[:, None])
    dist = np.linalg.norm(team[:, :, :3] - team[np.arange(len(r)), j, None, :3], axis=-1)
    i = np.where(mask.any(1), np.where(mask, dist, np.inf).argmin(1), -1)
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        index = np.full((len(d), 10), -1)
        index[f["r"], f["j"]] = np.arange(len(f["j"]))
        k = index[r, j]
        assert k.min() >= 0
        bits = f["bits"][k, :2].reshape(len(r), 8)[:, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["bins"])
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    mask = ~t["zone"] & ~t["drawn"]
    rows, cases, answers = [], [], []
    for mode, (name, cut, target) in enumerate(
        [("arrival", 0.5, "plant_lag"), ("hit", 0.35, "lag"), ("fire", 0.4, "shot"), ("down", 0.3, "death")]
    ):
        p = t[name]
        good = (t["first"] >= 64) & ((t["planter"] == j) if mode == 0 else (t[target] < t["plant_lag"]))
        lead = t[target]
        ids = np.flatnonzero(mask & (p >= cut))
        ids = ids[np.unique(seq[ids], return_index=True)[1]]
        x = ids[good[ids]]
        assert (lead[x] <= 640).all() and (lead[x] >= 64).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[mask])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lead[x]) / 64),
                two=int((lead[x] >= 128).sum()),
                early=int((t["first"][ids] < 64).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = r[a]
            match = d.iloc[s]
            who, ally = j[a], i[a]
            assert h[s, -1, who, 5] == t["health"][a]
            assert ally < 0 or (ally != who and ally // 5 == who // 5)
            traj, gap, diff = trails(h, s, who, ally if ally >= 0 else who)
            if ally < 0:
                traj = traj[:1]
            else:
                assert abs(gap[-1] - dist[a, ally]) < 0.51
            role = "T" + str(who + 1)
            friend = "T" + str(ally + 1) if ally >= 0 else ""
            prompt = (
                "Which angle could a teammate hold while you plant?"
                if ally >= 0
                else "Where could you break contact before planting?"
            )
            note = f"About {t['dist'][a]:.0f} route units to the nearer site. "
            note += "An ally is farther along by route." if t["screen"][a] else "Check the approach before committing."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {match.seconds}s after freeze",
                    play=f"You are {role} with C4 and {t['health'][a]:.0f} HP. {t['count'][a]} vs {t['opp'][a]} alive.",
                    kill=float(t["arrival"][a]),
                    reply=float(t["hit"][a]),
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=friend,
                    prompt=prompt,
                    note=note,
                )
            )
            out = ["Matched" if good[a] else "First second interrupted" if t["first"][a] < 64 else "Forecast missed"]
            planter = "You planted" if t["planter"][a] == who else "A teammate planted"
            labels = [
                ("shot", "Fired"),
                ("lag", "Took gun damage"),
                ("outgoing", "Dealt gun damage"),
                ("death", "Died"),
                ("plant_lag", planter),
            ]
            events = [(t[key][a], txt) for key, txt in labels if t[key][a] <= 640]
            for tick, txt in sorted(events):
                out.append(f"{txt} +{tick / 64:.2f}s")
            if t["plant_lag"][a] > 640:
                out.append("No plant within ten seconds")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if mode == 0 and a in (12081, 13430, 13867, 8012, 6209):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, p[a], gap, note, answers[-1])
    table = pd.DataFrame(rows)
    assert rows[0]["hits"] == 157 and rows[0]["n"] == 254
    print(table.to_string(index=False))
    table.to_csv(OUT / "quaydeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "quay.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
