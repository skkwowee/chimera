"""Revisit the shooter after a gun kill using only friendly traces.

Use the first qualifying pause per development round and mode. For
Watch lists require a prior estimated visual contact and a clear
static ray, no new opposing death, no current estimated contact.
Never use retrospective shooter identity to choose an alert.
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

MODES = ["Gun hit · 50%", "Return kill · 40%", "Line still open", "Line broken"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("Who can trade?", "After contact").replace("Compare eligible teammates", "Compare forecasts")
    s = s.replace("['−1s','−0.5s','−0.125s','+'+(c.age-0.125)+'s','+'+c.age+'s'][f]", "c.labels[f]")
    s = s.replace("1s BEFORE HIT", "EARLIER").replace("STEPS · 0.375s", "POSSIBLE SOUNDS · 0.125s")
    s = s.replace(
        "Estimated steps during the 0.375 seconds before pause",
        "Possible steps nearby, steps farther or near, and gunfire",
    )
    s = s.replace(
        '<p id="step">',
        '<div class="row"><small>Step ≤700</small><small>Step ≤1,100</small>'
        '<small>Gun ≤2,000</small></div><p id="step">',
    )
    s = s.replace(
        "Check the demo for a clear line from the other player’s position.",
        "Check the demo for cover and the cost of giving up the angle.",
    )
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='What changed after your kill?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+(c.mode===1?' you are killed in return':' you take gun damage');
 el('base').textContent=c.ally?'Your closest teammate is '+c.ally+'.':'You are the last one alive.';
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = (
        s[: s.index("<p>Pause at the first")]
        + """
<p>Review the shooter 24 or 32 ticks after the first post-kill pause. The shooter
and at least one opponent are alive. Forecast until two seconds from that first pause
or round end. A return kill requires an enemy firearm kill with the attacker
alive through that tick. Revealed times start at the update, at 64 ticks per second.</p>
<p>The line lists start with a second possible visual contact. At the update
there is no visible opponent by our estimate and no opposing death on the feed
in between. Check whether a wall now blocks the ray back to that old point.
It says nothing about where anyone is now. Each list takes the first qualifying
case per round. Cases may occur in multiple lists.</p>
<p>Gold marks show possible sounds during the last eight ticks at three distance
cutoffs in game units. A friendly source in range suppresses the matching cue.
Missing reports may resemble silence. Visibility and sound are demo estimates.
Only friendly positions appear. The diagram omits walls and height. Aim at
update points up. Both forecasts cover the same remaining window.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "c.labels[f]" in s and "cases[list[at]].ranking" in s and all(m in s for m in MODES)
    return s


def main():
    d = development()[0]
    with np.load(OUT / "lindenview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, e = t["r"], t["i"], t["e"]
    bits = np.stack([t["close"], t["steps"], t["loud"]], 1)
    rows, cases, answers = [], [], []
    valid = t["shift"] == 32
    for mode in range(4):
        name = "back" if mode == 1 else "hit"
        p = t["phase_p_back"] if mode == 1 else t["p_hit"]
        base = t["phase_base_back"] if mode == 1 else t["base_hit"]
        good = t[name].astype(bool)
        gate = [p >= 0.5, p >= 0.4, t["exposed"], t["watch"] & t["break_line"]][mode]
        ids = pick(t, valid & gate, p)
        x = ids[good[ids]]
        delay = t["exit" if mode == 1 else "incoming"][x]
        assert (delay >= 1).all() and (delay <= 128 - t["dt"][x]).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[valid])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                one=int((delay > 64).sum()),
                half=int((delay > 32).sum()),
                win=int(t["win"][ids].sum()),
                dealt=int(t["deal"][ids].sum()),
                exact=int((t["dt"][ids] == 32).sum()),
            )
        )
        shown = set()
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            ranking = (
                f"Updated {p[a]:.1%}. Earlier information only {base[a]:.1%}. "
                "Both models know the elapsed time and were fitted on survivors."
            )
            s = e[a]
            match = d.iloc[r[a]]
            who = i[a]
            age = int(t["age"][a])
            dt = int(t["dt"][a])
            ticks = [-64, -32, -8, age - dt, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            pose = h[0, -1]
            ok = (np.arange(10) // 5 == who // 5) & (np.arange(10) != who) & (pose[:, 5] > 0)
            dist = np.linalg.norm(pose[:, :3] - pose[who, :3], axis=1)
            ally = np.where(ok, dist, np.inf).argmin() if ok.any() else who
            assert (h[0, :, [who, ally], 5] > 0).all()
            assert (who == ally) == (t["allies"][a] == 1)
            traj, gap, diff = trails(h, 0, who, ally)
            state = "You fired since the first pause." if t["shot"][a] else "You held fire since the first pause."
            if t["damage"][a]:
                state += " You took gun damage."
            if not t["ready"][a]:
                state += " Check your ammo, reload and flash state."
            prompt = "Check your nearest route to cover and whether a teammate can help."
            if t["watch"][a]:
                prompt = (
                    "The static line to the last estimated contact point is "
                    + ("blocked." if t["break_line"][a] else "still open.")
                    + " Check your angle in the demo."
                )
            seconds = (t["clock"][a] - z["start"][s]) / 64
            turn = t["turn"][a]
            move = np.linalg.norm(h[0, 4, who, :3] - h[0, 3, who, :3])
            labels = [f"{(v - age) / 64:+.3f}s" for v in ticks[:3]] + ["First pause", "Update"]
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    labels=labels,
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
                    note=f"You turned {turn:.0f}° and moved {move:.0f} units in {dt} ticks.",
                )
            )
            out = []
            for key, title in [
                ("fire", "You fired"),
                ("incoming", "You took a hit"),
                ("outgoing", "You hit"),
                ("exit", "You died"),
            ]:
                if t[key][a] != 999:
                    out.append((t[key][a], f"{title} +{t[key][a]} ticks"))
            out = [v for _, v in sorted(out)]
            if not t["hit"][a]:
                out.append("No incoming gun damage")
            if t["exit"][a] == 999:
                out.append("You survived the window")
            if z["remaining"][s] < age - dt + 128:
                out.append("Round ended early")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], cases[-1]["play"], ranking, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "lindendeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "linden.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
