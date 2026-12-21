"""Review personal trade exposure before the next fight. Development only.

No shot, health decline or estimated opposing screen presence in the
past second. Require two possible opponents on the public roster. Select
the first qualifying pause of each round per mode and highest forecast
at that time. Show anonymous step timing and trajectories of the player
and their closest ally. No enemy telemetry. The optional later forecast
is stored only with the answer. It is never used to rank or select cards.
"""

import json

import numpy as np
import pandas as pd
from groveview16 import clock
from history16 import OUT, development
from jettydeck16 import trails
from larchdeck16 import MODES as OLD
from larchdeck16 import page as shell
from leanwarn16 import bounds
from marshview16 import first

MODES = ["Step count · 2%", "Any step model · 2%", "Three or more pulses", "Kill chance · 10%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("After your kill", "Before the next fight")
    s = s.replace("How exposed are you after the kill?", "If you get the kill, can you get out?")
    s = s.replace("Before and after impact", "Your last two seconds").replace("1.5s AGO", "2s AGO")
    s = s.replace("Five moments around the injury", "Seconds before the pause")
    s = s.replace("['−1.5s','−1s','−0.75s','Hit · −0.5s','Pause']", "['−2s','−1.5s','−1s','−0.5s','Pause']")
    s = s.replace("+' risk of being traded'", "+' chance of a kill followed by a trade'")
    s = s.replace(
        " players were traded in this list. Median time to death was ",
        " complete sequences. Median time from the pause to the first personal firearm event on successes was ",
    )
    s = s.replace(
        '<div id="squad"></div>',
        """
<style>
#pulse{display:grid;grid-template-columns:repeat(8,1fr);gap:5px;margin:5px 0}
#pulse i{height:13px;background:#344853;border-radius:3px}
#pulse i:nth-child(4){margin-right:5px}#pulse .active{background:#efba73}
#path{color:#efbe82;margin-top:7px}#result{overflow-wrap:anywhere}
</style>
<div class="row"><small>POSSIBLE STEPS · 1s</small><small>PAUSE</small></div>
<div id="pulse" aria-label="Estimated steps during the second before pause"></div>""",
    )
    s = s.replace('<p id="base">', '<p id="path"></p><p id="base">')
    s = s.replace(
        " el('estimate').textContent=",
        """
 el('pulse').innerHTML=c.cues.map(b=>b?'<i class="active"></i>':'<i></i>').join('');
 el('path').textContent=pct(c.kill)+' kill chance × '+pct(c.reply)+' trade risk given a kill';
 el('estimate').textContent=""",
    )
    return (
        s[: s.index("<p>The pause is half a second")]
        + """
<p>No gunfire of your own, health loss or sampled opponent on screen in the preceding second.
At least two opponents are alive. The eight marks cover the last second, oldest first.
Gold marks estimate step activity with no nearby friendly match in that 125 ms interval.
Missing reports can look like silence. The demo cannot establish what you heard.</p>
<p>A success requires you to kill one opponent in the next three seconds and survive that tick,
then die to another opponent within two seconds of that kill. The first two lists cross 2% joint
risk using step counts or presence. The third requires three occupied intervals in the latest
half second. The fourth requires 10% chance of a kill. Each list takes its first qualifying
pause per round. The lists overlap. The chart shows friendly movement and omits walls and floors.</p>
<p>After reveal, some kills have a second estimate from a later injury review.
That estimate uses the new situation after the kill. Compare it to the earlier conditional risk.
These examples are for replay review.</p>
</main>
"""
        + s[s.index("<script>") :]
    )


def main():
    d, h = development()[:2]
    with np.load(OUT / "marshview-local.npz") as f:
        t = dict(f)
    r, j, i = t["r"], t["j"], t["i"]
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(j, f["j"])
        bits = f["bits"][:, :2].reshape(len(r), 8)[:, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["bins"])
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    ticks = clock(d)
    matched = {}
    with np.load(OUT / "larchview-local.npz") as f:
        z = dict(f)
        for a in np.flatnonzero(z["kill"]):
            idx = (group[z["r"][a]], z["j"][a], z["tick"][a] - z["kill_age"][a])
            assert idx not in matched
            matched[idx] = a
    good = t["traded"]
    eligible = t["quiet"] & (t["opp"] >= 2)
    checks = [t["pulse"] >= 0.02, t["risk"] >= 0.02, t["bins"] >= 3, t["pulse_kill"] >= 0.10]
    seq = group[r]
    rows, cases, answers = [], [], []
    for mode, ok in enumerate(checks):
        kill, reply, p = [
            t[key] for key in (["kill", "reply", "risk"] if mode == 1 else ["pulse_kill", "pulse_reply", "pulse"])
        ]
        np.testing.assert_allclose(p, kill * reply)
        ids = first(t, seq, eligible & ok, kill if mode == 3 else p)
        x = ids[good[ids]]
        assert (t["first"][x] <= 192).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[eligible])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                kills=int((t["kill_lag"][ids] <= 192).sum()),
                median=float(np.median(t["first"][x]) / 64),
                one=int((t["first"][x] >= 64).sum()),
                clean=int((t["allfirst"][x] >= 64).sum()),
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
                "Can your teammate keep you covered if you go farther?"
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
                    kill=float(kill[a]),
                    reply=float(reply[a]),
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
            out = ["Traded" if good[a] else "Miss"]
            if t["first"][a] <= 192:
                out.append(f"First gun event or kill +{t['first'][a] / 64:.2f}s")
            if t["kill_lag"][a] <= 192:
                delta = t["kill_lag"][a]
                out.append(f"Kill +{delta / 64:.2f}s")
                b = matched.get((seq[a], who, ticks[s] + delta))
                if b is not None:
                    assert good[a] == z["traded"][b]
                    out.append(
                        f"Updated trade risk at +{(delta + z['kill_age'][b]) / 64:.2f}s was {z['trade_score'][b]:.1%}"
                    )
            else:
                out.append("No qualifying kill in 3s")
            if t["death"][a] <= 320:
                out.append(f"Died +{t['death'][a] / 64:.2f}s")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if mode == 1 and a in (48358, 100842, 91693):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, p[a], reply[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    assert rows[0]["hits"] == 43 and rows[1]["hits"] == 30
    print(table.to_string(index=False))
    table.to_csv(OUT / "marshdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "marsh.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
