"""After a gun kill, what is the next risk to the shooter?

Show only the selected player and nearest living teammate in anonymous
roles. Compare forecasts with and without the shooter's extra step
history. The comparison still includes friendly signals. Predictions
are fixed at the pause. Reveal times are measured from the pause.
First threshold crossing per round, with highest estimate on ties.
Development only. Lead is time to the target event on correct calls.
"""

import json

import numpy as np
import pandas as pd
from arborscore16 import pick
from cedardeck16 import MODES as OLD
from cedardeck16 import page as shell
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role

MODES = ["Hit taken · 50%", "Later hit · 30%", "Killed in return · 35%", "Hit dealt · 40%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("Who can trade?", "After the kill").replace("Compare eligible teammates", "Compare step evidence")

    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='Can you break contact or cover the next angle?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you take a gun hit','you take your first hit after half a second',
 'you are killed in return','you deal gun damage'][c.mode];
 el('base').textContent=c.ally?'Your closest teammate is '+c.ally+'.':'You are the last one alive.';
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = (
        s[: s.index("<p>Pause at the first")]
        + """
<p>Pause on the shooter at the first eighth-second mark after a gun kill, measured
from the original injury. The player survived to this pause. Scrub the movement of the
shooter and closest living teammate. Aim at pause points up. The map omits walls and floors.</p>
<p>Forecast the next two seconds or until round end. Count only gun damage across teams.
Later hit requires the first incoming hit more than 32 ticks from pause. Killed in return
requires an opposing firearm kill with the opponent alive through that tick. A hit dealt
can be against any opponent. Delays start at pause, with 64 ticks per second.</p>
<p>The gold bars mark possible step reports within 1,100 units in three eighth-second bins.
Missing messages may resemble silence. Compare the forecast with a model that retains
team signals and gunfire but omits the extra personal step features. The difference
cannot tell us what anyone heard. Scores near 100% can still miss.
Review one first call per round in each overlapping list.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "c.trails.length" in s and "cases[list[at]].ranking" in s
    assert "Teammate held at last live sample" in s
    return s


def main():
    d = development()[0]
    with np.load(OUT / "rowanview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["nearest"], t["e"]
    assert (i // 5 == j // 5).all()
    assert ((i == j) == (t["allies"] == 1)).all()
    bits = np.stack([t["old"], t["past"], t["steps"]], 1)
    rows, cases, answers = [], [], []
    modes = [("hit", 0.50, "incoming"), ("late", 0.30, "incoming"), ("back", 0.35, "exit"), ("deal", 0.40, "outgoing")]
    for mode, (name, cut, lag) in enumerate(modes):
        p = t["phase_back"] if name == "back" else t["p_" + name]
        base = t["phase_base_back"] if name == "back" else t["base_" + name]
        good = t[name].astype(bool)
        ids = pick(t, p >= cut, p)
        x = ids[good[ids]]
        delay = t[lag][x]
        assert (delay >= 1).all() and (delay <= 128).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        close = ids[t["close"][ids]]
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r)),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                one=int((delay >= 64).sum()),
                half=int((delay >= 32).sum()),
                win=int(t["win"][ids].sum()),
                recent=len(close),
                recent_hits=int(good[close].sum()),
                new=int((base[ids] < cut).sum()),
                new_hits=int(good[ids[base[ids] < cut]].sum()),
                short=int((~t["full"][ids]).sum()),
            )
        )
        shown = set()
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            ranking = (
                f"With step history {p[a]:.1%}. Without it {base[a]:.1%}. "
                "Both forecasts include the available team signals and gunfire."
            )
            s = e[a]
            match = d.iloc[r[a]]
            who, ally = i[a], j[a]
            age = int(t["age"][a])
            ticks = [-64, -32, -8, age - 8, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            assert (h[0, :, [who, ally], 5] > 0).all()
            traj, gap, diff = trails(h, 0, who, ally)
            if who != ally:
                assert abs(t["gap"][a] - gap[-1]) < 0.51
            state = (
                "You may be flashed."
                if t["flash"][a]
                else ("Your gun appears ready." if t["ready"][a] else "Check your item, ammo and reload.")
            )
            if t["close"][a]:
                state += " Possible nearby step in the latest eighth."
            if t["post_loud"][a]:
                state += " Possible gunfire after the kill."
            prompt = "Check the line back to cover and whether a teammate can help."
            if who == ally:
                prompt = "Check how long you stay exposed after the shot."
            seconds = (t["clock"][a] - z["start"][s]) / 64
            turn = abs((h[0, 4, who, 3] - h[0, 3, who, 3] + 180) % 360 - 180)
            move = np.linalg.norm(h[0, 4, who, :3] - h[0, 3, who, :3])
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['hp'][a]:.0f} HP. "
                    f"You got a kill {int(t['clock'][a] - t['death'][a])} ticks ago.",
                    state=state,
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj if who != ally else traj[:1],
                    gap=gap,
                    diff=diff,
                    ally=role(ally) if who != ally else "",
                    prompt=prompt,
                    live=True,
                    age=age / 64,
                    note=f"You turned {turn:.0f}° and shifted {move:.0f} units in the latest eighth.",
                )
            )
            out = []
            for key, title in [
                ("fire", "You fired"),
                ("incoming", "You took a hit"),
                ("outgoing", "You hit"),
                ("exit", "You died"),
                ("relief", "An ally hit the attacker"),
            ]:
                if t[key][a] != 999:
                    out.append((t[key][a], f"{title} +{t[key][a]} ticks"))
            out = [v for _, v in sorted(out)]
            if not t["hit"][a]:
                out.append("No incoming gun damage")
            if not t["lost"][a]:
                out.append("You survived the window")
            if not t["full"][a]:
                out.append("Round ended early")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], ranking, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "rowandeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "rowan.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
