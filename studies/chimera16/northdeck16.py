"""Review the first high-risk gun activity warning per round. Development only."""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from marshdeck16 import MODES as OLD
from marshdeck16 import page as shell
from marshview16 import first

MODES = ["All · 40%", "Full HP · 40%", "New step · 40%", "Distant ally · 40%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("Before the next fight", "A second to prepare").replace(
        "If you get the kill, can you get out?", "Who can cover your next move?"
    )
    s = (
        s.replace("chance of a kill followed by a trade", "chance of gun activity with time to prepare")
        .replace("kill chance × ", "any gun activity · ")
        .replace("trade risk given a kill", "damage risk given timely activity")
    )
    s = s.replace(" complete sequences.", " timely warnings.")
    return (
        s[: s.index("<p>No gunfire")]
        + """
<p>You have had no shots, HP loss or sampled screen contact over the last second.
Gold marks show possible steps in each eighth of a second, oldest first, with no nearby friendly match.
Missing reports look like silence. The demo cannot establish what you heard.
The chart only shows friendly movement and omits walls and floors.</p>
<p>Count a shot by you or a firearm hit in either direction one to five seconds ahead.
An earlier shot by you, damage exchanged with opponents, kill or death spoils the warning.
Shots may miss. Each list takes the first forecast of at least 40% per round, breaking ties in time by risk.
Full HP also requires no shot since freeze. New step means a pulse in the last half second after a blank half second.
Distant ally requires a nearest teammate over 600 units away. Lists overlap. For replay review only.</p></main>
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
    p = t["risk"]
    good = t["clean"]
    rows, cases, answers = [], [], []
    for mode, mask in enumerate(
        [r >= 0, t["no_discharge"] & (t["hp"] == 100), t["step"] & ~t["old_step"], (i >= 0) & (t["gap"] > 600)]
    ):
        ids = first(t, seq, mask & (p >= 0.4), p)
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
                "Can your teammate keep you covered if you move?"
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
                    kill=float(t["soon"][a]),
                    reply=float(t["given_harm"][a]),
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
                "Timely warning"
                if good[a]
                else "No gun activity within 5s"
                if t["first"][a] > 320
                else "Other early event"
                if t["first"][a] >= 64
                else "Less than a second to prepare"
            ]
            for key, txt in [
                ("fire", "Fired"),
                ("outgoing", "Dealt gun damage"),
                ("lag", "Took gun damage"),
                ("kill_lag", "Kill"),
                ("death", "Death"),
            ]:
                if t[key][a] <= 320:
                    out.append(f"{txt} +{t[key][a] / 64:.2f}s")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if mode == 0 and a in (39859, 177206, 36310, 58104):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    assert rows[0]["hits"] == 277 and rows[0]["n"] == 692
    print(table.to_string(index=False))
    table.to_csv(OUT / "northdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "north.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
