"""Practice recognizing personal exposure. Anonymous friendly replay only.

Gold marks convey estimated step timing. Alignment may involve any
living ally. No unobserved opponent telemetry is serialized. Results
are replay labels, not causal advice. Development only.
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
from pineview16 import labels

MODES = ["Incoming · 25%", "Shot then hit · 20%", "Death · 20%", "Fire unhurt · 25%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("A second to prepare", "Who can cover you?").replace(
        "Who can cover your next move?", "Could a teammate see the same angle?"
    )
    s = s.replace(
        "+' chance of gun activity with time to prepare'",
        "+' '+['take a gun hit','fire then take a gun hit','die','fire without a gun hit or death'][c.mode]",
    )
    s = s.replace(
        "+' any gun activity · '+pct(c.reply)+' damage risk given timely activity'",
        "+' hit before firing · '+pct(c.reply)+' fire before hit'",
    )
    s = s.replace(
        " timely warnings. Median time from the pause to the first personal firearm event on successes was ",
        " matched. Mean '+pct(g.forecast)+'. On matches, median time to first gun activity or death was ",
    )
    return (
        s[: s.index("<p>Count a shot")]
        + """
<p>Every forecast needs a clear first second. An earlier shot by you, damage exchanged with opponents,
kill or death rules it out. Watch the next four seconds. Incoming means you take firearm damage.
Shot then hit requires you to fire strictly before taking gun damage. Death counts any death.
Fire unhurt requires a shot without incoming firearm damage or death through five seconds or round end.
A shot can miss. Estimates are separate and need not add up.</p>
<p>Each list takes its first threshold crossing per round and favors the highest score at that time.
An aligned ally is roughly within 600 units and facing within 46° of your direction, ahead or behind,
with a loaded weapon by the demo estimate. Any teammate can qualify. The trail shows only the nearest.
Alignment alone cannot establish mutual cover. Lists overlap. Use for replay practice.</p></main>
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

    with np.load(OUT / "pineview-local.npz") as f:
        v = dict(f)
    for k in ("r", "i", "j"):
        np.testing.assert_array_equal(v[k], t[k])
    rows, cases, answers = [], [], []

    y = labels(t)
    lead = np.minimum(t["first"], t["death"])
    for mode, (name, cut) in enumerate([("hit", 0.25), ("punished", 0.20), ("down", 0.20), ("safe", 0.25)]):
        p = v[name]
        good = y[name]
        mask = r >= 0
        ids = first(t, seq, p >= cut, p)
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
                median=float(np.median(lead[x]) / 64),
                two=int((lead[x] >= 128).sum()),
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

            aligned = max(v["behind"][a], v["ahead"][a]) > 0.30
            ready = "Gun ready" if v["ready"][a] else "Readiness uncertain"
            flag = "Aligned ally" if aligned else "No aligned ally"
            note = f"{ready} · {flag}. You moved {t['travel'][a]:.0f} units in 0.5s."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {t['seconds'][a]:.2f}s after freeze",
                    play=f"You are {role} on {t['hp'][a]:.0f} HP. {t['team'][a]} vs {t['opp'][a]} alive.",
                    kill=float(v["surprised"][a]),
                    reply=float(v["punished"][a]),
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
                ["Took a gun hit", "Shot then hit", "Died", "Fired without gun damage or death"][mode]
                if good[a]
                else "First second interrupted"
                if t["allfirst"][a] < 64
                else "Forecast missed"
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

            if mode == 0 and a in (4187, 194943, 169027, 152789, 75263, 177206):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, note, p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    assert rows[0]["hits"] == 151 and rows[0]["n"] == 539 and rows[1]["hits"] == 42
    print(table.to_string(index=False))
    table.to_csv(OUT / "pinedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "pine.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
