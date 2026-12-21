"""Second contact drills on development gun kills.

At first Rowan pause select one case per round and mode. Only the
shooter's trail and one living ally are shown. No rival pose or
body-facing estimates are displayed. A comparison button retrieves
the closest other-series case in the same drill by pre-outcome
health, sight, roster, motion and cues. No outcome or prediction is
in the similarity features. Answers are stored separately.
"""

import json

import numpy as np
import pandas as pd
from arborscore16 import pick
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from lindendeck16 import MODES as OLD
from lindendeck16 import page as shell
from refugegrid16 import read
from tarndeck16 import role

MODES = ["Second contact · 50%", "Late hit · 25%", "Shared sight", "First hit · 20%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("After contact", "Second contact")
    s = s.replace("Gun ≤2,000", "Gun after kill").replace(
        "steps farther or near, and gunfire", "steps within 1,100 and gunfire after kill"
    )
    s = s.replace("POSSIBLE SOUNDS · 0.125s", "POSSIBLE SOUNDS")
    s = s.replace('<button id="advance">', '<button id="similar">Find a similar play</button> <button id="advance">')
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='Who can take the next fight?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['the second contact hits you','first incoming hit after half a second',
 'a teammate hits the second contact','you hit first in the timing window'][c.mode];
 el('base').textContent=c.ally?(c.shared?'Possible shared sight with ':'Nearest teammate ')
 +c.ally+'.':'You are the last one alive.';
 el('similar').textContent=origin>=0?'Return to original':'Find a similar play';
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = s.replace("function render(){", "let origin=-1; function render(){")
    s = s.replace("function reset(){", "function reset(){origin=-1;")
    s = s.replace("onclick=()=>{at=", "onclick=()=>{origin=-1;at=")
    s = s.replace(
        "el('advance').onclick",
        """
el('similar').onclick=()=>{
 const here=list[at], dest=origin<0?cases[here].near:origin;
 const prev=origin<0?here:-1;
 el('miss').checked=false; reset(); origin=prev;
 at=list.indexOf(dest);render();
};
el('advance').onclick""",
    )
    s = (
        s[: s.index("<p>Review the shooter")]
        + """
<p>Pause one to eight ticks after your gun kill. Check whether you can cover the next
angle together. Only friendly traces appear. Your aim at pause points up.
The second contact is the other potentially visible opponent nearest your aim.
Visibility uses approximate map, field of view, smoke and flash checks.</p>
<p>Use the comparison button to jump to a similar case from another series.
Matching uses the situation at pause. It can cross maps. Watch how the spacing,
aim and timing differ. The diagram omits walls and elevation.</p>
<p>Check the next two seconds or until round end. Count gun damage between teams.
Late hit requires no incoming hit for the first 32 ticks. Shared sight asks
whether any teammate hits the second contact. First hit requires your first
hit on that contact at ticks 17–64, before you take gun damage or an ally hits that
contact. A miss can mean an ally was faster. Each list selects its first case
per round. Time runs at 64 ticks per second.</p>
<p>The gold bars show possible footsteps in the past eight ticks and gunfire
within 2,000 units since the kill. They omit bins with a friendly source in range.
These cues cannot establish what was heard. Friendly information is assumed.
Both estimates use only information through the pause.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "let origin=-1" in s and all(a in s for a in MODES)
    return s


def neighbours(t, idx, series):
    def v(k):
        return t[k][idx].astype(float)

    x = np.c_[
        v("hp") / 50,
        v("speed") / 150,
        v("turn").clip(max=60) / 30,
        v("allies") / 3,
        v("foes") / 3,
        v("angle") / 15,
        v("range") / 800,
        v("seen") * 3,
        v("ready"),
        v("steps"),
        v("shared"),
        v("post_loud"),
        v("track"),
    ]
    dis = ((x[:, None] - x[None]) ** 2).sum(2)
    group = series[t["r"][idx]]
    dis[group[:, None] == group] = np.inf
    choice = dis.argmin(1)
    assert (group != group[choice]).all()
    return choice


def main():
    d = development()[0]
    with np.load(OUT / "juniperview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, e = t["r"], t["i"], t["e"]
    bits = np.stack([t["close"], t["steps"], t["post_loud"]], 1)
    rows, cases, answers = [], [], []
    for mode, (name, lag, cut) in enumerate(
        [
            ("same_hit", "threat", 0.5),
            ("late", "incoming", 0.25),
            ("ally_hit", "assist", 0.0),
            ("window", "response", 0.2),
        ]
    ):
        valid = t["seen"] if mode != 1 else r >= 0
        p = t["p_" + name]
        base = t["base_" + name]
        good = t[name].astype(bool)
        gate = t["shared"] if mode == 2 else (p >= cut)
        ids = pick(t, valid & gate, p)
        x = ids[good[ids]]
        delay = t[lag][x]
        assert (delay >= 1).all() and (delay <= 128).all()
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
                featured=int((t["cover"][ids] <= 128).sum()),
            )
        )
        shown = set()
        ordered = ids[np.argsort(-p[ids], kind="stable")]
        neighbors = neighbours(t, ordered, d.series.to_numpy()) + len(cases)
        for a, near in zip(ordered, neighbors, strict=True):
            ranking = (
                f"With contact and support features {p[a]:.1%}. With earlier features only {base[a]:.1%}. "
                "Neither uses the other player’s body orientation."
            )
            s = e[a]
            match = d.iloc[r[a]]
            who = i[a]
            age = int(t["age"][a])
            dt = 8
            ticks = [-64, -32, -8, age - 8, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            ally = t["coverer"][a] if t["shared"][a] else t["nearest"][a]
            assert ally >= 0 and ally // 5 == who // 5
            assert (h[0, :, [who, ally], 5] > 0).all()
            assert (who == ally) == (t["allies"][a] == 1)
            traj, gap, diff = trails(h, 0, who, ally)
            state = "Your gun appears ready." if t["ready"][a] else "Check your reload, ammo and flash state."
            if t["seen"][a]:
                state += " Check a possible second contact in the demo."
            if t["shared"][a]:
                prompt = "Check whether both of you can hold this angle without blocking each other."
            elif t["seen"][a]:
                prompt = "How much would you have to move to reach cover?"
            else:
                prompt = "Check how long you stay exposed after the kill."
            seconds = (t["clock"][a] - z["start"][s]) / 64
            turn = t["turn"][a]
            move = np.linalg.norm(h[0, 4, who, :3] - h[0, 3, who, :3])
            labels = [f"{(v - age) / 64:+.3f}s" for v in ticks[:4]] + ["Pause"]
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    labels=labels,
                    shared=bool(t["shared"][a]),
                    near=int(near),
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
                ("threat", "Second contact hit you"),
                ("response", "You hit second contact"),
                ("assist", "An ally hit second contact"),
            ]:
                if t[key][a] != 999:
                    out.append((t[key][a], f"{title} +{t[key][a]} ticks"))
            out = [v for _, v in sorted(out)]
            if not t["hit"][a]:
                out.append("No incoming gun damage")
            if t["exit"][a] == 999:
                out.append("You survived the window")
            if not t["full"][a]:
                out.append("Round ended early")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], cases[-1]["play"], ranking, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "juniperdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "juniper.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
