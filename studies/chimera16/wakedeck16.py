"""First alert per round as the response to a teammate injury develops.

Historical friendly traces, anonymous pulses and shared status only.
Later predictions and realized outcomes remain hidden until requested.
Times are relative to the pause except for the marked injury itself.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import MODES as OLD
from tarndeck16 import page as shell
from tarndeck16 import role
from wakeview16 import AGES, labels, take

MODES = ["Before loss · 30%", "With time · 20%", "After loss · 60%", "Hit back · 20%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("The next two seconds", "After the hit").replace(
        "Can you cover each other?", "Can you still cover your teammate?"
    )
    s = s.replace("Your last two seconds", "Around impact").replace("2s AGO", "1s BEFORE HIT")
    s = s.replace("['−2s','−1.5s','−1s','−0.5s','Pause']", "['−1s','−0.5s','−0.125s','Impact','+'+c.age+'s']")
    s = s.replace("POSSIBLE STEPS · 1s", "STEPS · 0.5s").replace("second before pause", "half second before pause")
    s = s.replace("repeat(8,1fr)", "repeat(4,1fr)").replace("nth-child(4)", "nth-child(2)")
    s = s.replace("c.ally ? c.gap[f]", "!c.live && f===4 ? 'Teammate marker held at impact' : c.ally ? c.gap[f]")
    s = (
        s[: s.index(" el('path').textContent")]
        + """
 el('question').textContent=c.live?'Can you still cover your teammate?':'What changed after you lost your teammate?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you fire first while your teammate lives',
 'you fire first while they live, with at least 0.5s lead','you fire first',
 'you hit the attacker before taking gun damage'][c.mode];
 el('base').textContent=c.live?c.ally+' has '+c.health+' HP.':c.ally+' is already down.';
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = (
        s[: s.index("<p>One of you")]
        + """
<p>Start with an ally taking gun damage. Pause 0.125, 0.25, 0.5 or 1 second later.
You have yet to shoot or take gun damage since impact. Your aim at pause points up.
If the ally died, their marker stays at impact. Walls and elevation are omitted.
Gold marks show possible footsteps in eighths of a second up to the pause.
A missing report can look like silence. Shared friendly information is assumed.
We cannot tell what anyone heard.</p>
<p>Look ahead until three seconds after impact or round end. Fire first means you shoot
at any target before you take gun damage or die. With time also requires that the shot
comes at least half a second after the pause. Hit back requires gun damage to the
original attacker before you take gun damage or die. Ties fail strict order.</p>
<p>Lists show the first qualifying pause per round and can overlap.
Lead and result times start at the pause. Advance asks for the next scheduled
estimate for the same player while still eligible. A shot can already have been planned.</p></main>
"""
        + s[s.index("<script>") :]
    )
    s = s.replace(
        '<footer><button id="reveal">',
        """<article>
<button id="advance">Advance to next estimate</button>
<div id="update" aria-live="polite" style="margin-top:.7rem;line-height:1.55"></div>
</article><footer><button id="reveal">""",
    )
    s = s.replace("el('result').textContent='';", "el('result').textContent='';el('update').textContent='';")
    s = s.replace(
        "el('reveal').onclick=",
        """
el('advance').onclick=()=>{el('update').textContent=answers[list[at]].update};
el('reveal').onclick=""",
    )
    assert "c.pick" not in s and "two seconds" not in s and all(a in s for a in MODES)
    return s


def reveal(t, a, ok):
    out = ["Matched" if ok else "Miss"]
    log = []
    age = t["age"][a]
    for key, event in [
        ("fire", "You fired"),
        ("lag", "You took gun damage"),
        ("death", "You died"),
        ("answer", "You hit the original attacker"),
        ("assist_kill", "You killed the attacker"),
        ("lost", "Ally took further gun damage"),
        ("ally_dead", "Ally died"),
    ]:
        dt = t[key][a]
        if age < dt <= 192:
            log.append((dt - age, event))
    for dt, event in sorted(log):
        out.append(f"{event} +{dt / 64:.2f}s")
    if t["fire"][a] > 192:
        out.append("No shot from you")
    if not t["full"][a]:
        out.append("Round shortened follow-up")
    return out


def update(t, a, nxt):
    b = nxt[a]
    if b < 0:
        return "No later eligible estimate for this player and injury."
    assert t["k"][b] == t["k"][a] and t["age"][b] > t["age"][a]
    status = f"Your teammate has {t['ally_hp'][b]:.0f} HP." if t["ally_live"][b] else "Your teammate is down."
    return (
        f"After another {(t['age'][b] - t['age'][a]) / 64:g}s, you have {t['health'][b]:.0f} HP. {status} "
        f"Chance of firing first changed from {t['first'][a]:.0%} to {t['first'][b]:.0%}. "
        f"Chance of hitting the attacker first changed from {t['assist'][a]:.0%} to {t['assist'][b]:.0%}."
    )


def main():
    d = development()[0]
    with np.load(OUT / "wakeview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    ages = np.searchsorted(AGES, t["age"])
    idx = np.full((max(t["k"]) + 1, 5), -1)
    idx[t["k"], ages] = np.arange(len(e))
    nxt = idx[t["k"], ages + 1]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bits = f["sound"][k[:, None], i[:, None], 0, t["age"][:, None] // 8 + np.arange(4)]
    np.testing.assert_array_equal(bits.sum(1), t["steps"])
    y = labels(t, t)
    rows, cases, answers = [], [], []
    targets = [
        ("split_support", 0.30, "fire", True),
        ("delay_support", 0.20, "fire", True),
        ("first", 0.60, "fire", False),
        ("assist", 0.20, "answer", False),
    ]
    for mode, (name, cut, key, live) in enumerate(targets):
        p = t[name]
        good = y[name.removeprefix("split_")]
        q = t["ally_live"] == live
        ids = take(t, q & (p >= cut), p)
        x = ids[good[ids]]
        delay = t[key][x] - t["age"][x]
        assert (delay >= 1).all() and (delay <= 192 - t["age"][x]).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        second = ids[nxt[ids] >= 0]
        b = nxt[second]
        np.testing.assert_array_equal(y["first"][b], y["first"][second])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[q])),
                revised=len(second),
                new_brier=np.square(t["first"][b] - y["first"][b]).mean(),
                frozen_brier=np.square(t["first"][second] - y["first"][second]).mean(),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                one=int((delay >= 64).sum()),
                after=int(y["after"][ids].sum()),
                cover=int(y["cover"][ids].sum()),
                trade=int(y["trade"][ids].sum()),
                assist=int(y["assist"][ids].sum()),
                both=int(y["both"][ids].sum()),
                short=int((~t["full"][x]).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = e[a]
            match = d.iloc[r[a]]
            who, ally = i[a], j[a]
            age = t["age"][a]
            ticks = [-64, -32, -8, 0, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if not live:
                h[0, -1, ally] = h[0, 3, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            assert abs(gap[3] - t["gap"][a]) < 0.51
            state = (
                "You may be flashed."
                if t["flash"][a]
                else ("Your gun appears ready." if t["ready"][a] else "Check your item, ammo and reload.")
            )
            prompt = "Can you cover the same approach?" if live else "Could you reach cover before taking a fight?"
            seconds = (t["clock"][a] - z["start"][s]) / 64
            turn = abs((h[0, 4, who, 3] - h[0, 3, who, 3] + 180) % 360 - 180)
            move = np.linalg.norm(h[0, 4, who, :3] - h[0, 3, who, :3])
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['health'][a]:.0f} HP. {role(ally)} took a hit {age / 64:g}s ago.",
                    state=state,
                    health=int(t["ally_hp"][a]) if live else 0,
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=live,
                    age=age / 64,
                    note=f"Since impact you turned {turn:.0f}° and ended {move:.0f} units from where you started.",
                )
            )
            out = reveal(t, a, good[a])
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out), update=update(t, a, nxt)))
            if a in (10287, 9088, 12200, 12839, 101157, 47587, 34189):
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], role(who), p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "wakedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "wake.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
