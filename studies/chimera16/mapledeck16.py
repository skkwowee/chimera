"""Review a quiet helper when a teammate takes gun damage.

Through-pause estimates with no demo rival orientation information.
Only friendly traces appear, stopping the injured ally at the last
shown living sample. First per round in each overlapping list. Match
similar situations in another series without using observed outcomes.
"""

import json

import numpy as np
import pandas as pd
from arborscore16 import pick
from history16 import OUT, development
from jettydeck16 import trails
from juniperdeck16 import MODES as OLD
from juniperdeck16 import page as shell
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role

MODES = ["Exchange · 35%", "Later exchange · 20%", "Who takes the hit?", "Clean hit · 40%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("Second contact", "Covering a teammate")
    s = s.replace("POSSIBLE SOUNDS", "POSSIBLE STEPS · 0.375s")
    s = s.replace("Step ≤700", "Earlier").replace("Step ≤1,100", "").replace("Gun after kill", "Latest")
    s = s.replace(
        "Possible steps nearby, steps within 1,100 and gunfire after kill", "Possible footsteps over three bins"
    )
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='Can you cover the teammate who took a hit?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+c.forecast;
 el('base').textContent=c.ally+(c.live?' is still alive.':' is down.');
"""
        + s[s.index(" el('similar').textContent") :]
    )
    s = (
        s[: s.index("<p>Pause one to eight")]
        + """
<p>Pause on a teammate who has yet to fire or take a gun hit since the injury.
There is a possible visual contact. The drill follows the opponent closest to
your aim among estimated contacts. Only friendly paths appear. Aim at pause points up.
Review actual cover in the demo. Gold bars indicate possible footsteps in three
eight-tick bins. Estimates of sight and sound cannot establish perception.</p>
<p>Forecast the next two seconds or until round end. Each list takes the earliest
qualifying pause per round. Exchange requires your first incoming or outgoing
gun damage to involve this contact after tick 16, with no shot from you through
tick 8. Later exchange requires damage after tick 32 and no shot through tick 16.
There are 64 ticks per second.</p>
<p>Who takes the hit asks which of you this contact damages first, including a
third possibility for neither or a tie. Clean hit requires you to damage this
contact and survive without taking gun damage. The comparison button finds
a similar pause in another series without using outcomes. The two estimates
and the match use no enemy orientation data.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "let origin=-1" in s and all(a in s for a in MODES)
    return s


def neighbours(t, idx, series):
    def v(k):
        return t[k][idx].astype(float)

    x = np.c_[
        v("health") / 50,
        v("velocity") / 150,
        v("rotation").clip(max=60) / 30,
        v("ally_live"),
        v("age") / 64,
        v("angle") / 15,
        v("range") / 800,
        v("seen") * 3,
        v("ready"),
        v("steps"),
        v("shared"),
        v("loud"),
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
    with np.load(OUT / "mapleview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bins = f["sound"][k[:, None], i[:, None], 0, t["age"][:, None] // 8 + np.arange(4)]
        np.testing.assert_array_equal(bins.sum(1), t["step32"])
        bits = bins[:, 1:]
    rows, cases, answers = [], [], []
    risk = t["role_ref"]
    option = risk[:, 1:].argmax(1) + 1
    calls = [
        ("notice", "exchange", 0.35, "a qualifying exchange"),
        ("warning", "exchange", 0.2, "a later exchange"),
        ("role", "role_lag", 0.4, ""),
        ("safe", "response", 0.4, "a clean hit"),
    ]
    for mode, (name, lag, cut, desc) in enumerate(calls):
        valid = t["ally_live"] if mode == 2 else r >= 0
        if mode == 2:
            p = risk[np.arange(len(i)), option]
            base = risk[:, 0]
            good = t["role"] == option
        else:
            p = t["lead_" + name]
            base = t["lead_factor"] if mode == 1 else t["p_" + name] if mode == 3 else t["lead_warning"]
            good = t[name].astype(bool)
        ids = pick(t, valid & (p >= cut), p)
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
                opened=int(t["opened"][ids].sum()),
                alive=int(t["ally_live"][ids].sum()),
            )
        )
        shown = set()
        ordered = ids[np.argsort(-p[ids], kind="stable")]
        neighbors = neighbours(t, ordered, d.series.to_numpy()) + len(cases)
        for a, near in zip(ordered, neighbors, strict=True):
            who, ally = i[a], j[a]
            live = bool(t["ally_live"][a])
            forecast = desc
            if mode == 2:
                forecast = "you take the first hit" if option[a] == 1 else f"{role(ally)} takes the first hit"
                ranking = f"You {risk[a, 1]:.1%}. {role(ally)} {risk[a, 2]:.1%}. Neither or tie {risk[a, 0]:.1%}."
            elif mode == 0:
                ranking = (
                    f"Exchange after tick 16 with no shot through tick 8 {p[a]:.1%}. "
                    f"After tick 32 with no shot through tick 16 {t['lead_warning'][a]:.1%}."
                )
            elif mode == 1:
                ranking = f"Direct estimate {p[a]:.1%}. Estimate split into waiting and exchange {base[a]:.1%}."
            else:
                ranking = f"Compact estimate {p[a]:.1%}. Expanded estimate {base[a]:.1%}."
            s = e[a]
            match = d.iloc[r[a]]
            age = int(t["age"][a])
            ticks = [-64, -32, -8, 0, age] if age else [-64, -32, -16, -8, 0]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if not live:
                h[0, -1, ally] = h[0, 3, ally]
            assert (h[0, :, [who, ally], 5] > 0).all()
            traj, gap, diff = trails(h, 0, who, ally)
            state = "A view may have just opened." if t["opened"][a] else "Check how long you held this view."
            if t["loud"][a]:
                state += " Possible gunfire nearby."
            if not t["ready"][a]:
                state += " Check your reload, ammo and flash state."
            prompt = (
                "Check the angle you can hold while covering your teammate."
                if live
                else "Check your exit from this angle."
            )
            seconds = (t["clock"][a] - z["start"][s]) / 64
            labels = [f"{(v - age) / 64:+.3f}s" for v in ticks[:4]] + ["Pause"]
            if age:
                labels[3] = "Impact"
            else:
                labels[4] = "Impact"
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    labels=labels,
                    near=int(near),
                    forecast=forecast,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['health'][a]:.0f} HP. {role(ally)} took a hit {age} ticks ago.",
                    state=state,
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=live,
                    note=f"Your aim changed by {t['rotation'][a]:.0f}° in the latest eighth of a second.",
                )
            )
            out = []
            for key, title in [
                ("fire", "You fired"),
                ("incoming", "You took a hit"),
                ("outgoing", "You hit"),
                ("exit", "You died"),
                ("threat", "Contact hit you"),
                ("response", "You hit contact"),
                ("repeat", "Contact hit your teammate"),
            ]:
                if t[key][a] != 999:
                    out.append((t[key][a], f"{title} +{t[key][a]} ticks"))
            out = [v for _, v in sorted(out)]
            if mode == 2 and t["role"][a] == 0:
                out.append("Neither or tie")
            if t["exit"][a] == 999:
                out.append("You survived the window")
            if z["remaining"][s] < age + 128:
                out.append("Round ended early")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], cases[-1]["play"], ranking, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "mapledeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "maple.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
