"""Offline review of first qualifying visible opportunities in development.

All prompts use historical friendly trajectories and anonymized
probabilities. No identity or location of an opponent is serialized.
The optional advance uses the broad model when contact is no longer
estimated on screen. Later events are disclosed only after reveal.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role
from wakeview16 import take
from yarndeck16 import page as shell
from yarndeck16 import reveal, update
from yarnview16 import AGES, labels
from zephyrgrid16 import FILE, TASKS
from zephyrnet16 import path

MODES = ["Best window · 30%", "Next ⅛ s · 40%", "⅛ to ½ s · 30%", "Trade · 25%", "Hit back · 45%"]


def page():
    s = shell()
    options = "".join(f'<option value="{i}">{name}</option>' for i, name in enumerate(MODES))
    s = s[: s.index("<option")] + options + s[s.index("</select>") :]
    s = s.replace("The first shot", "Cover and response")
    s = s.replace("first shot after ½ s and by 2 s", "you trade your teammate")
    s = s.replace("How much time do you have to respond?", "Can you return fire in time?")
    s = s.replace(
        "Pause at a teammate’s injury",
        """Calls require possible screen contact at the pause.
No opponent positions are shown. Aim, smoke, map rays and flash fields only approximate vision.
The next estimate switches to a general model if contact disappears.
Pause at a teammate’s injury""",
    )
    s = s.replace(
        "Ties fail strict order.",
        """A trade requires the original attacker to kill your teammate,
then you to kill the attacker within two seconds of their death and after the pause.
The trade can use any weapon. Ties fail strict order.""",
    )
    s = s.replace(
        "The tallest bar is gold",
        "Each bar forecasts the first qualifying shot, even in the trade list. The tallest bar is gold",
    )
    s = s.replace(
        "el('check').textContent=c.note;",
        """el('check').textContent=c.note+
        ' Estimated chance of hitting back '+pct(c.returning)+', trading '+pct(c.trade)+
        ' and surviving the next two seconds or to round end '+pct(c.safe)+'.';""",
    )
    assert "you trade your teammate" in s
    return s


def estimates(t):
    with np.load(path("strict", "trace")) as broad:
        np.testing.assert_array_equal(broad["idx"], np.arange(len(t["r"])))
        dist = broad["tick"].astype(float)
        direct = broad["direct"].astype(float)
    with np.load(OUT / "zephyrfit-local.npz") as f:
        idx = f["idx"]
        np.testing.assert_array_equal(idx, np.flatnonzero(t["seen"]))
        dist[idx] = f["tick"]
        direct[idx] = f["direct"]
    # Normalize for the last floating-point digit.
    dist /= dist.sum(1, keepdims=True)
    t["tick_p"] = dist[:, :16]
    t["none"] = dist[:, 16]
    t["first"] = 1 - t["none"]
    for key in ["instant", "soon", "trade", "counter"]:
        t[key] = direct[:, TASKS.index(key)]
    t["survive"] = 1 - direct[:, TASKS.index("death")]


def main():
    d = development()[0]
    with np.load(OUT / "yarnview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    ages = np.searchsorted(AGES, t["age"])
    idx = np.full((max(t["k"]) + 1, len(AGES) + 1), -1)
    idx[t["k"], ages] = np.arange(len(e))
    nxt = idx[t["k"], ages + 1]
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bits = f["sound"][k[:, None], i[:, None], 0, t["age"][:, None] // 8 + np.arange(4)]
    np.testing.assert_array_equal(bits.sum(1), t["step32"])
    y = labels(t, t)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        y["trade"] = f["response"] == 4
    estimates(t)
    rows, cases, answers = [], [], []
    pred = t["tick_p"]
    np.testing.assert_allclose(pred.sum(1) + t["none"], 1.0)
    np.testing.assert_allclose(pred.sum(1), t["first"])
    assert (pred >= 0).all()
    peak = pred.argmax(1)
    actual = np.where(y["first"], (t["fire"] - t["age"] - 1) // 8, -1)
    short = z["remaining"][e] < t["age"] + 128
    targets = [
        ("exact", 0.30, "fire"),
        ("instant", 0.40, "fire"),
        ("soon", 0.30, "fire"),
        ("trade", 0.25, "assist_kill"),
        ("counter", 0.45, "answer"),
    ]
    for mode, (name, cut, key) in enumerate(targets):
        p = pred.max(1) if mode == 0 else t[name]
        good = (actual == peak) if mode == 0 else y[name]
        ids = take(t, t["seen"] & (p >= cut), p)
        x = ids[good[ids]]
        delay = t[key][x] - t["age"][x]
        assert (delay >= 1).all() and (delay <= 128).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        second = ids[nxt[ids] >= 0]
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[t["seen"]])),
                revised=len(second),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                one=int((delay >= 64).sum()),
                any_shot=int(y["first"][ids].sum()),
                cover=int(y["cover"][ids].sum()),
                support=int(y["support"][ids].sum()),
                trades=int(y["trade"][ids].sum()),
                counter=int(y["counter"][ids].sum()),
                short=int(short[x].sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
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
                    peak=int(peak[a]),
                    dist=pred[a].round(7).tolist(),
                    none=float(t["none"][a]),
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['health'][a]:.0f} HP. {role(ally)} took a hit {age / 64:g}s ago.",
                    returning=float(t["counter"][a]),
                    trade=float(t["trade"][a]),
                    safe=float(t["survive"][a]),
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
                    note=f"You turned {turn:.0f}° and shifted {move:.0f} units since the previous slider frame.",
                )
            )
            out = [line.replace("(1 ticks)", "(1 tick)") for line in reveal(t, a, good[a], short[a])]
            if y["trade"][a]:
                out.append("Traded the teammate")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(bin=int(actual[a]), ok=bool(good[a]), desc=" · ".join(out), update=update(t, a, nxt)))
            if a in ids[:3] or a in ids[~good[ids]][:2] or a in x[:2]:
                print(
                    a,
                    mode,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    role(who),
                    p[a],
                    peak[a],
                    actual[a],
                    answers[-1]["desc"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "zephyrdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "zephyr.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
