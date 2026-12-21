"""Compare a frozen forecast with an update 16 ticks later.

Friendly histories and anonymous sound proxies only. Use first calls
in the quiet subset of Ebonyview. Comparators match on the initial
friendly state. Opposing outcomes appear only after reveal.
"""

import json

import numpy as np
import pandas as pd
from alderdeck16 import MODES as OLD
from alderdeck16 import page as shell
from beechdeck16 import match
from cedarview16 import first
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role

MODES = ["Same opponent · 40%", "Later contact · 20%", "Trade · 20%", "Fire after ally · 50%"]


def page():
    s = shell()
    for j, (before, after) in enumerate(zip(OLD, MODES, strict=True)):
        s = s.replace(f'value="{j}">{before}</option>', f'value="{j}">{after}</option>')
    s = s.replace("Your first shot after a loss", "A quarter second later").replace(
        "Can you get a shot off before you take damage?", "What changed in a quarter second?"
    )
    s = s.replace(
        "['Hit first','Same rival','Trade and live','Linked loss']", "['Same rival','Later contact','Trade','You fire']"
    )
    s = s.replace("!c.live && f===4", "!c.live && f>=2")
    s = s.replace("Break down the forecast", "Compare with earlier information")
    s = (
        s[: s.index("<p>Pause one to eight ticks")]
        + """
<p>The third frame marks the first check after a teammate falls. Pause 16 ticks later.
You have no recent shot or estimated sight. You face up at the pause.
The ally stops at their last live sample. Walls and height are omitted.
Bars mark possible footsteps and gun reports over eighths of a second.
These estimates assume shared friendly information. Actual hearing is unknown.</p>
<p>Contact means taking or dealing gun damage involving the original killer.
Later contact requires over half a second to contact and a quarter second
without a shot or gun exchange. A trade means killing that opponent by gun
and surviving the tick. The last list requires another ally to have fired
between checks. The bars overlap.</p>
<p>Each list keeps the first qualifying call per round. Compare a similar
starting position from another series. Both forecasts target the time
from this pause to two seconds after the death or round end.
The older information is scored on players still eligible now.
A change cannot establish the value of moving or waiting.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "Later contact" in s and all(v in s for v in MODES)
    return s


def main():
    d = development()[0]
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        initial = dict(f)
    with np.load(OUT / "ebonyview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e, src = (t[key] for key in ("r", "i", "j", "e", "src"))
    allowed = t["blind"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    assert not (allowed & (t["seen"] | t["shot"] | ~initial["blind"][src])).any()
    np.testing.assert_array_equal(initial["clock"][src] + 16, t["clock"])
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        k = np.searchsorted(f["e"], e)
        np.testing.assert_array_equal(f["e"][k], e)
        prior = f["heard"][k, i, :, 0]
    with np.load(OUT / "ebonyview-scene-local.npz") as f:
        k = np.searchsorted(f["e"], e)
        np.testing.assert_array_equal(f["e"][k], e)
        fresh = f["heard"][k, i]
    np.testing.assert_array_equal(fresh.any(2), np.c_[t["steps"], t["loud"]])
    cues = np.concatenate([prior[:, :, None], fresh], 2).reshape(len(e), 6)
    forecasts = [t["touch_lane_link"], t["via_lane_warning"], t["via_lane_trade"], t["p_react"]]
    calls = [
        ("link", "delay", 0.4, "you exchange gun damage with the same opponent"),
        ("warning", "delay", 0.2, "you have later contact"),
        ("trade", "wait", 0.2, "you trade"),
        ("react", "fire", 0.5, "you fire after an ally"),
    ]
    rows, cases, answers = [], [], []
    for mode, (key, lag, cut, desc) in enumerate(calls):
        p = forecasts[mode]
        good = t[key]
        group = allowed & t["peer_shot"] if mode == 3 else allowed
        elig = np.flatnonzero(group & (p >= cut))
        ids = elig[first(r[elig], t["clock"][elig], p[elig])]
        x = ids[good[ids]]
        delay = t[lag][x]
        start = np.minimum(t["fire"][x], t["exchange"][x])
        assert (delay >= 1).all() and (delay <= 128).all() and (start <= delay).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[group])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(delay) / 64),
                half=int((delay > 32).sum()),
                one=int((delay > 64).sum()),
                early=int((start > 32).sum()),
                decision=float(np.median(start) / 64),
                win=int(t["won"][ids].sum()),
            )
        )
        order = ids[np.argsort(-p[ids], kind="stable")]
        similar = match(initial, src[order], d.series.to_numpy()) + len(cases)
        shown = set()
        for a, near in zip(order, similar, strict=True):
            who, ally = i[a], j[a]
            s = e[a]
            entry = d.iloc[r[a]]
            age = int(t["age"][a])
            since = int(t["clock"][a] - t["death"][a])

            assert 17 <= since <= 24
            old = age - 16
            before = -1 if initial["tick"][src[a]] == t["death"][a] else old - 8
            ticks = [-32, before, old, old + 8, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            assert h[0, 1, ally, 5] > 0 and h[0, 2, ally, 5] == 0
            h[0, 2:, ally] = h[0, 1, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            state = "No recent estimated visual contact."
            if not t["ready"][a]:
                state += " Check flash, clip and reload."
            peer = t["peer"][a]
            prompt = "No other helper at the first check. Where could you disengage?"
            if peer >= 0:
                mate = initial["i"][peer]
                assert mate != who and mate != ally and mate // 5 == who // 5
                action = "fired" if t["peer_shot"][a] else "did not fire"
                status = " and fell" if t["peer_dead"][a] else ""
                prompt = f"{role(mate)} {action}{status} between checks. Can you get back to cover?"
            laws = [float(v[a]) for v in forecasts]
            assert all(0 <= v <= 1 for v in laws)
            ranking = (
                f"Earlier information only {t['freeze_' + key][a]:.1%}. "
                f"Updated forecast {p[a]:.1%}. Both use the remaining time."
            )
            seconds = (t["clock"][a] - z["start"][s]) / 64
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    labels=[f"{(v - age) / 64:+.3f}s" for v in ticks[:4]] + ["Pause"],
                    near=int(near),
                    forecast=desc,
                    match=" vs ".join(x.upper() for x in entry.pair.split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['hp'][a]:.0f} HP. {role(ally)} died {since} ticks ago.",
                    state=state,
                    p=float(p[a]),
                    cues=cues[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=False,
                    laws=laws,
                    note="Compare your aim in frames three and five. What angle can you still cover?",
                )
            )
            out = []
            for name, title in [
                ("fire", "You fired"),
                ("incoming", "You took damage"),
                ("outgoing", "You dealt damage"),
                ("answer", "You hit the killer"),
                ("from_killer", "The killer hit you"),
                ("wait", "You traded"),
                ("selfdeath", "You died"),
            ]:
                if t[name][a] != 999:
                    out.append((t[name][a], f"{title} +{t[name][a]} ticks"))
            result = [v for _, v in sorted(out)]

            if t["link"][a]:
                result.append("Damage involved the same opponent")
            elif t["contact"][a]:
                result.append("Damage involved only other opponents")
            if not t["risk"][a]:
                result.append("You survived the window")
            if z["remaining"][s] < age - since + 128:
                result.append("Round ended early")
            result.append("T won" if entry.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(result)))
            if good[a] not in shown or a in (414, 548, 18639, 5064, 17418, 16149, 15929, 17280):
                shown.add(good[a])
                print(
                    a,
                    mode,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    cases[-1]["play"],
                    ranking,
                    cases[-1]["cues"],
                    answers[-1]["desc"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "ebonydeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "ebony.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
