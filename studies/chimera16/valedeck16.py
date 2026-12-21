"""At a teammate's fresh injury, can you shoot before you take damage?

Only friendly trajectories through impact, readiness estimates and
anonymous reports are displayed. Each list opens on the first
qualifying event in a round. Estimates require shared team telemetry.
No information on future shots or enemy location is on the prompt.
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
from valeview16 import labels, take

MODES = ["Fire first · 50%", "Time to fire · 30%", "Hit first · 20%", "Return damage · 15%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("The next two seconds", "After an ally is hit").replace(
        "Can you cover each other?", "Can you respond in time?"
    )
    s = s.replace("Your last two seconds", "Your last second").replace("2s AGO", "1s AGO")
    s = s.replace("['−2s','−1.5s','−1s','−0.5s','Pause']", "['−1s','−0.5s','−0.25s','−0.125s','Impact']")
    s = (
        s[: s.index(" el('path').textContent")]
        + """
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you fire before taking gun damage',
 'you fire first with half a second of lead','you take gun damage before firing',
 'you hit the attacker before taking gun damage'][c.mode];
 el('base').textContent=c.ally+' was just hit and has '+c.health+' HP.';
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = (
        s[: s.index("<p>One of you")]
        + """
<p>Pause at a teammate’s first gun injury in at least one second. You are alive and have
not fired in the last half second. Slider samples get closer together near impact.
The review assumes friendly information is shared. Arrows omit walls and elevation.
Gold marks estimate possible steps in eighths of a second, ending at impact.
A missing report can look like silence. Perception and communication are unknown.</p>
<p>Look ahead three seconds or to round end. Fire first means shooting before taking gun damage
or dying, regardless of target. Hit first includes never firing after being hit. Ties count for neither.
Time to fire also requires half a second before your first shot, gun damage in either direction or death.
Return damage requires hitting the original attacker with a gun before taking gun damage or dying.</p>
<p>Lead is measured from the teammate’s injury to the listed event on matches.
Each list includes its first alert per round. Lists overlap. A quick shot could already have been
planned before the injury.</p></main>
"""
        + s[s.index("<script>") :]
    )
    s = s.replace(
        '<footer><button id="reveal">',
        """<article>
<button id="advance">Advance half a second</button>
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
    s = s.replace(
        "A quick shot could already have been",
        "Advance shows a separate estimate for the remaining 2.5 seconds when you are still eligible. "
        "A quick shot could already have been",
    )
    assert "c.pick" not in s and "two seconds" not in s and all(a in s for a in MODES)
    return s


def reveal(t, a, ok):
    out = ["Matched" if ok else "Miss"]
    log = []
    for key, event in [
        ("fire", "You fired"),
        ("lag", "You took gun damage"),
        ("death", "You died"),
        ("outgoing", "You dealt gun damage"),
        ("answer", "You hit the original attacker"),
        ("lost", "Ally took further damage"),
        ("ally_dead", "Ally died"),
    ]:
        dt = t[key][a]
        if dt <= 192:
            log.append((dt, event))
    for dt, event in sorted(log):
        out.append(f"{event} +{dt / 64:.2f}s")
    if t["fire"][a] > 192:
        out.append("No shot from you")
    if not t["full"][a]:
        out.append("Round shortened follow-up")
    return out


def update(t, a, z):
    if not t["live32"][a]:
        return "No update at +0.50s. You already fired, took gun damage, died or the round ended."
    e = t["e"][a]
    i = t["i"][a]
    j = t["j"][a]
    at = np.flatnonzero(z["off"] == 32).item()
    before = z["x"][e, 5, i]
    current = z["x"][e, at, i]
    turn = abs((current[3] - before[3] + 180) % 360 - 180)
    gap = np.linalg.norm(current[:3] - before[:3])
    hp = z["x"][e, at, j, 5]
    assert (hp > 0) == t["ally_live32"][a]
    status = f"{role(j)} has {hp:.0f} HP." if hp > 0 else f"{role(j)} has died."
    return (
        f"At +0.50s you moved {gap:.0f} units and turned {turn:.0f}°. {status} "
        f"Chance of you firing first changed from {t['front_first'][a]:.0%} to {t['at32_first'][a]:.0%}. "
        f"Chance of you damaging the attacker first is now {t['at32_assist'][a]:.0%}."
    )


def main():
    d = development()[0]
    with np.load(OUT / "valeview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    ix = [0, 1, 2, 3, 5]
    np.testing.assert_array_equal(z["off"][ix], [-64, -32, -16, -8, 0])
    h = z["x"][:, ix]
    with np.load(OUT / "valeview-events-local.npz") as f:
        _, k = np.unique(e, return_inverse=True)
        for key in ("r", "j", "tick"):
            np.testing.assert_array_equal(f[key][k], t[key])
        bits = f["pulse"][k, i, 0, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["steps"])
    y = labels(t)
    q = t["quiet"]
    rows, cases, answers = [], [], []
    targets = [("first", 0.50, "fire"), ("wait", 0.30, "fire"), ("caught", 0.20, "lag"), ("assist", 0.15, "answer")]
    for mode, (name, cut, key) in enumerate(targets):
        p = t["front_" + name]
        good = y[name]
        ids = take(t, q & (p >= cut), p)
        x = ids[good[ids]]
        delay = t[key][x]
        assert (delay >= 1).all() and (delay <= 192).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        second = ids[t["live32"][ids]]
        observed = y["first"][second]
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[q])),
                revised=len(second),
                forecast32=t["at32_first"][second].mean(),
                rate32=observed.mean(),
                first_brier32=np.square(t["at32_first"][second] - observed).mean(),
                frozen_brier32=np.square(t["front_first"][second] - observed).mean(),
                alive32=int(t["ally_live32"][second].sum()),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                one=int((delay >= 64).sum()),
                late=int(y["late"][x].sum()),
                assist=int(y["assist"][x].sum()),
                cover=int(y["cover"][x].sum()),
                down=int(y["down"][x].sum()),
                short=int((~t["full"][x]).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = e[a]
            match = d.iloc[r[a]]
            who, ally = i[a], j[a]
            traj, gap, diff = trails(h, s, who, ally)
            assert abs(gap[-1] - t["gap"][a]) < 0.51
            state = (
                "You may be flashed."
                if t["flash"][a]
                else ("Your gun appears ready." if t["ready"][a] else "Check your item, ammo and reload.")
            )
            prompt = (
                "Is there cover on the way to your teammate?" if gap[-1] > 700 else "Can you cover the same approach?"
            )
            seconds = (t["tick"][a] - z["start"][s]) / 64
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You are {role(who)} with {t['hp'][a]:.0f} HP. {t['team'][a]} vs {t['opp'][a]} alive.",
                    state=state,
                    health=int(t["ally_hp"][a]),
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    note=f"Your gap changed from {gap[0]} to {gap[-1]} units over the last second.",
                )
            )
            out = reveal(t, a, good[a])
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out), update=update(t, a, z)))
            if a in (1532, 24349, 9888, 9852, 20859, 22025, 28208, 9777, 24819, 5362, 19997):
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], role(who), p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "valedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "vale.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
