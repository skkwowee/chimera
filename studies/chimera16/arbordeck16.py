"""Which eligible teammate responds to a gun injury? Development replay.

Show friendly paths, possible local step pulses, and a ranked list
of anonymous eligible teammates. All forecasts use only shared demo
estimates available by the pause. Actual responders stay hidden until
reveal. Tied first actions count as no unique responder.
"""

import json

import numpy as np
import pandas as pd
from arborgrid16 import FILE
from arborscore16 import byplayer, pick
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role
from wakedeck16 import MODES as OLD
from wakedeck16 import page as shell
from yarndeck16 import reveal

MODES = ["First shooter · 45%", "Shooter and time · 25%", "First return hit · 20%", "Trade · 12%"]
WINDOWS = ["1–8", "9–32", "33–64", "65–128"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("After the hit", "Who answers first?").replace("Around impact", "Friendly movement")
    s = s.replace(
        "['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s'][f]",
        "(c.age?['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s']:['−1s','−0.5s','−0.25s','−0.125s','Impact'])[f]",
    )
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='Who can follow up on the hit?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you shoot first','you shoot first in ticks '+c.when,
 'you land the first return hit','you trade the loss'][c.mode];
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
<p>Pause on a teammate’s gun injury or every eighth of a second up to one second later.
At least two other players are alive, have been quiet for half a second through impact
and have yet to shoot, take gun damage or die since. Compare their chances using the
team button. For timed shots the comparison uses the highlighted interval for everyone.</p>
<p>Count the next two seconds at 64 ticks per second or stop at round end.
A qualifying shot may have any target. A return hit must damage the original attacker with a gun.
Both require action before personal gun damage or death. The first qualifying helper must be unique.
A trade means killing the original attacker within two seconds after that opponent kills your teammate.
Each list takes its first qualifying call per round. Lists can overlap.</p>
<p>Only the selected player and injured teammate are drawn. A downed teammate stays at impact.
Aim at pause points up. Walls and elevation are omitted. Gold marks indicate possible step reports.
Missing reports can resemble silence. Shared team information is assumed. What players heard,
saw or intended remains unknown. Review the demo before drawing conclusions.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "c.when" in s and "cases[list[at]].ranking" in s and all(a in s for a in MODES)
    return s


def main():
    d = development()[0]
    with np.load(FILE) as f:
        g = dict(f)
    with np.load(OUT / "arborcalls-local.npz") as f:
        m = dict(f)
    np.testing.assert_array_equal(m["ids"], np.arange(len(g["r"])))
    assert len(np.unique(g["group"])) == len(np.unique(g["r"]))
    with np.load(OUT / "yarnview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bits = f["sound"][k[:, None], i[:, None], 0, t["age"][:, None] // 8 + np.arange(4)]
    np.testing.assert_array_equal(bits.sum(1), t["step32"])

    rows, cases, answers = [], [], []
    short = z["remaining"][e] < t["age"] + 128
    multi = g["qty"] > 1
    dist = dict(m, who=byplayer(m["shot"]))
    targets = [("who", 0.45, "delay"), ("shot", 0.25, "delay"), ("counter", 0.20, "hit"), ("trade", 0.12, "late")]
    for mode, (name, cut, key) in enumerate(targets):
        prob = dist[name][:, :-1]
        p = prob.max(1)
        top = prob.argmax(1)
        good = g[name] == top
        ids = pick(g, multi & (p >= cut), p)
        x = ids[good[ids]]
        delay = g[key][x]
        assert (delay >= 1).all() and (delay <= 128).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[g["r"][ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(g["r"][multi])),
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
                traded=int((g["trade"][ids] < 4).sum()),
                death=int(g["death"][ids].any(1).sum()),
                win=int((g["end"][ids] % 2).sum()),
            )
        )
        shown = set()
        for u in ids[np.argsort(-p[ids], kind="stable")]:
            choice = top[u] // 4 if mode == 1 else top[u]
            when = WINDOWS[top[u] % 4]
            a = g["idx"][u, choice]
            assert a >= 0 and multi[u]
            weights = prob[u, top[u] % 4 :: 4] if mode == 1 else prob[u]
            entries = [f"{role(g['slot'][u, k])} {weights[k]:.1%}" for k in np.argsort(-weights) if g["valid"][u, k]]
            ranking = (
                ("First shot in ticks " + when if mode == 1 else MODES[mode].split(" ·")[0])
                + " · "
                + " · ".join(entries)
            )
            s = e[a]
            match = d.iloc[r[a]]
            who, ally = i[a], j[a]
            age = t["age"][a]
            live = bool(t["ally_live"][a])
            ticks = [-64, -32, -8, 0, age] if age else [-64, -32, -16, -8, 0]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if not live:
                h[0, -1, ally] = h[0, 3, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            assert abs(gap[3 if age else 4] - t["gap"][a]) < 0.51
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
                    when=when,
                    ranking=ranking,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['health'][a]:.0f} HP. {role(ally)} took a hit {age / 64:g}s ago.",
                    state=state,
                    health=int(t["ally_hp"][a]) if live else 0,
                    p=float(p[u]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=live,
                    age=age / 64,
                    note=f"You turned {turn:.0f}° and shifted {move:.0f} units since the previous slider frame.",
                )
            )

            out = reveal(t, a, good[u], short[a])
            for target, lag, title in [
                ("who", "delay", "First shooter"),
                ("counter", "hit", "First return hit"),
                ("trade", "late", "Trade"),
            ]:
                actor = g[target][u]
                if actor < 4:
                    out.append(f"{title} by {role(g['slot'][u, actor])} +{g[lag][u]} ticks")
                elif g[lag][u] != 999:
                    out.append(title + " tied")
                else:
                    out.append("No " + title.lower())
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[u]), desc=" · ".join(out)))
            if good[u] not in shown:
                shown.add(good[u])
                print(u, mode, cases[-1]["match"], cases[-1]["meta"], ranking, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "arbordeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "arbor.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
