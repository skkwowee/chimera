"""Replay the first decision after a teammate's gun death in development.

Show only the two friendly traces, anonymous step estimates and team
forecasts at the pause. Future events stay in a separate answer array.
"""

import json

import numpy as np
import pandas as pd
from arborscore16 import pick
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role
from wakedeck16 import MODES as OLD
from wakedeck16 import page as shell

MODES = ["Trade · 40%", "Quick trade · 25%", "Later trade · 12%", "Personal death · 35%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("After the hit", "Who can trade?").replace("Around impact", "Friendly movement")
    s = s.replace(
        "['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s'][f]",
        "['−1s','−0.5s','−0.125s','+'+(c.age-0.125)+'s','+'+c.age+'s'][f]",
    )
    s = s.replace("Teammate marker held at impact", "Teammate held at last live sample")
    s = (
        s.replace("STEPS · 0.5s", "STEPS · 0.375s")
        .replace("half second before pause", "0.375 seconds before pause")
        .replace("repeat(4,1fr)", "repeat(3,1fr)")
    )
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='Can you follow up safely?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you trade','you trade within half a second',
 'you trade after half a second','you die before the window closes'][c.mode];
"""
        + s[s.index(" el('base').textContent") :]
    )
    s = s.replace("Advance to next estimate", "Compare eligible teammates")
    s = s.replace(
        "el('update').textContent=answers[list[at]].update", "el('update').textContent=cases[list[at]].ranking"
    )
    s = (
        s[: s.index("<p>Start with an ally")]
        + """
<p>Pause at the first eighth of a second after an ally dies, measured from their initial gun injury.
Their killer is still alive. Each list takes its first qualifying forecast per round.
Compare the living teammates with the team button. Lists can overlap.</p>
<p>A trade requires you to kill that opponent with a gun and survive the same tick.
Quick and later split at 32 ticks from pause. Trade and death windows end two seconds after
the ally died or at round end. Times on the slider are relative to the original injury.
Revealed delays start at pause, with 64 ticks per second.</p>
<p>Your aim at pause points up. The teammate stays at their last living sample.
Walls and elevation are omitted. Gold marks show possible footsteps during the last
three eighths of a second. Missing reports can resemble silence. Shared friendly
information is assumed. Use the demo to check actual angles. Perception and intent remain unknown.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "cases[list[at]].ranking" in s and all(a in s for a in MODES)
    return s


def main():
    d = development()[0]
    with np.load(OUT / "cedarview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        k = np.searchsorted(f["e"], e)
        np.testing.assert_array_equal(f["e"][k], e)
        bits = f["heard"][k, i, 0, ::-1]
    rows, cases, answers = [], [], []
    for mode, (name, cut) in enumerate([("trade", 0.40), ("early", 0.25), ("late", 0.12), ("dead", 0.35)]):
        p = t["p_" + name]
        good = t[name].astype(bool)
        ids = pick(t, p >= cut, p)
        x = ids[good[ids]]
        delay = t["selfdeath" if mode == 3 else "wait"][x]
        assert (delay >= 1).all() and (delay <= 128).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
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
            )
        )
        shown = set()
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            group = np.flatnonzero(e == e[a])
            entries = [f"{role(i[k])} {p[k]:.1%}" for k in group[np.argsort(-p[group])]]
            ranking = MODES[mode].split(" ·")[0] + " · " + " · ".join(entries)
            s = e[a]
            match = d.iloc[r[a]]
            who, ally = i[a], j[a]
            age = int(t["age"][a])
            ticks = [-64, -32, -8, age - 8, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if t["tick"][a] == t["death"][a]:
                h[0, 3, ally] = z["x"][s, np.searchsorted(z["off"], -1), ally]
            assert h[0, 3, ally, 5] > 0
            h[0, 4, ally] = h[0, 3, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            state = (
                "You may be flashed."
                if t["flash"][a]
                else ("Your gun appears ready." if t["ready"][a] else "Check your item, ammo and reload.")
            )
            prompt = "Did your view just open, or were you already holding the angle?"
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
                    f"{role(ally)} died {int(t['clock'][a] - t['death'][a])} ticks ago.",
                    state=state,
                    health=0,
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=False,
                    age=age / 64,
                    note=f"You turned {turn:.0f}° and shifted {move:.0f} units since the previous slider frame.",
                )
            )

            out = []
            for key, title in [("fire", "You fired"), ("wait", "You traded"), ("selfdeath", "You died")]:
                if t[key][a] != 999:
                    out.append(f"{title} +{t[key][a]} ticks")
            if not t["trade"][a]:
                out.append("You did not trade")
            if not t["dead"][a]:
                out.append("You survived the window")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], ranking, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "cedardeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "cedar.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
