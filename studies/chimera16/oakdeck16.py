"""Rehearse timely gun damage and compare estimates on first warnings.

Only the observer and a friendly trajectory are serialized on the card.
The fitted probabilities use North's estimates and Oak's calibration.
The outcome and eventual winner stay behind the review control.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from marshview16 import first
from northdeck16 import MODES as OLD
from northdeck16 import page as shell

MODES = ["Damage · 40%", "Activity · 40%", "North calls", "Player history · 40%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("A second to prepare", "A shot or a hit?").replace(
        "Who can cover your next move?", "Can you break contact safely?"
    )
    s = s.replace(
        "+' chance of gun activity with time to prepare'",
        "+(c.mode===0?' chance of timely gun damage':' chance of timely gun activity')",
    )
    s = s.replace(
        "+' any gun activity · '+pct(c.reply)+' damage risk given timely activity'",
        "+' original estimate · '+pct(c.reply)+' any gun activity by 5s'",
    )
    s = s.replace(
        " timely warnings. Median time from the pause to the first personal firearm event on successes was ",
        " successes. Mean forecast '+pct(g.forecast)+'. On successes, median time to first gun activity was ",
    )
    return (
        s[: s.index("<p>Count a shot")]
        + """
<p>The Damage list needs a firearm hit in either direction between one and five seconds ahead.
Activity also counts shots you fire, including misses. Either task fails on an earlier personal
shot, damage exchanged with opponents, kill or death. Median lead ends at the first shot or gun damage.</p>
<p>Each list takes the first forecast at 40% or above each round. The highest qualifying score at that moment wins.
North calls keeps the original activity triggers and shows the revised estimate.
Player history includes your previous quiet pauses. Lists overlap. Review the misses too.</p></main>
"""
        + s[s.index("<script>") :]
    )


def main():
    d, h = development()[:2]
    with np.load(OUT / "northview-local.npz") as f:
        t = dict(f)
    r, j, i = t["r"], t["j"], t["i"]
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        index = np.full((len(d), 10), -1)
        index[f["r"], f["j"]] = np.arange(len(f["j"]))
        k = index[r, j]
        assert k.min() >= 0
        bits = f["bits"][k, :2].reshape(len(r), 8)[:, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["bins"])
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]

    with np.load(OUT / "oakview-local.npz") as f:
        v = dict(f)
    for k in ("r", "i", "j"):
        np.testing.assert_array_equal(v[k], t[k])
    rows, cases, answers = [], [], []
    harm = np.minimum(t["lag"], t["outgoing"]) <= 320
    for mode, name in enumerate(("harm", "risk", "joint_clean", "combined_clean")):
        p = v[name]
        raw = v["raw_harm" if mode == 0 else "raw"]
        trigger = raw if mode == 2 else p
        good = t["clean"] & (harm if mode == 0 else True)
        mask = r >= 0
        ids = first(t, seq, trigger >= 0.4, trigger)
        x = ids[good[ids]]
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
                median=float(np.median(t["first"][x]) / 64),
                two=int((t["first"][x] >= 128).sum()),
                damage=int((np.minimum(t["lag"][x], t["outgoing"][x]) <= 320).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = r[a]
            match = d.iloc[s]
            who, ally = j[a], i[a]
            assert h[s, -1, who, 5] == t["hp"][a]
            assert ally < 0 or (ally != who and ally // 5 == who // 5)
            traj, gap, diff = trails(h, s, who, ally if ally >= 0 else who)
            if ally < 0:
                traj = traj[:1]
            else:
                assert abs(gap[-1] - t["gap"][a]) < 0.51
            side = "T" if who < 5 else "CT"
            role = side + str(who % 5 + 1)
            friend = side + str(ally % 5 + 1) if ally >= 0 else ""
            prompt = (
                "Can you move back into your teammate’s line of sight?"
                if ally >= 0
                else "Where could you break the line after a shot?"
            )
            note = f"You moved {t['travel'][a]:.0f} units in 0.5s. Step cues in {t['bins'][a]} of 4 bins."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {t['seconds'][a]:.2f}s after freeze",
                    play=f"You are {role} on {t['hp'][a]:.0f} HP. {t['team'][a]} vs {t['opp'][a]} alive.",
                    kill=float(raw[a]),
                    reply=float(v["soon"][a]),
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

            out = [
                "Timely hit"
                if mode == 0 and good[a]
                else "Timely activity"
                if good[a]
                else "Shot without gun damage"
                if t["clean"][a]
                else "No gun activity within 5s"
                if t["first"][a] > 320
                else "Earlier interruption"
                if t["first"][a] >= 64
                else "Less than one second of warning"
            ]
            events = [
                (t[key][a], txt)
                for key, txt in [
                    ("fire", "Fired"),
                    ("outgoing", "Dealt gun damage"),
                    ("lag", "Took gun damage"),
                    ("kill_lag", "Kill"),
                    ("death", "Death"),
                ]
                if t[key][a] <= 320
            ]
            for tick, txt in sorted(events):
                out.append(f"{txt} +{tick / 64:.2f}s")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if mode == 0 and a in (39859, 177206, 36310, 180134, 161724):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, raw[a], p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    assert rows[0]["hits"] == 44 and rows[0]["n"] == 97 and rows[2]["hits"] == 277
    print(table.to_string(index=False))
    table.to_csv(OUT / "oakdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "oak.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
