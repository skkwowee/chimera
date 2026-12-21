"""Who survives a trade? Player-side replay for development drills.

Each list uses the first call per round. Back requires both a trade and
a later opposing firearm death. Use conditional estimates from training
trades multiplied by the pre-trade probability. All estimates stop at
the pause. Additional checks apply the same threshold to lagged steps,
a teammate's steps, and a posture baseline. Separate the forecasts and
friendly movement from the later outcomes shown on reveal.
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

MODES = ["Trade and live · 35%", "Later trade and live · 12%", "Traded back · 8%", "Trade and win · 25%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("Who can trade?", "After the trade")
    s = (
        s[: s.index(" el('question').textContent")]
        + """
 el('question').textContent='After a trade, could you get back to cover?';
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['you trade and live','you trade later and live',
 'you trade and get traded back','you trade and your team wins'][c.mode];
"""
        + s[s.index(" el('base').textContent") :]
    )
    s = (
        s[: s.index("<p>A trade requires")]
        + """
<p>You must get the gun kill within two seconds of your teammate’s death and live through
the tick. Later means more than half a second after pause. Check survival for two seconds
from your trade or to round end. Traded back requires an opponent to kill you with a gun
in that window and survive the tick. Trade and win requires a team round win.</p>
<p>The slider is relative to the original hit. Delays are from pause at 64 ticks per second.
Lead measures time to your trade on matches. The gold bars show possible step reports
within 1,100 units over three eighths of a second. A smaller 700-unit check uses the latest eighth.
The model assumes shared friendly information. These estimates do not establish perception.</p>
<p>Your current aim points up. Walls and elevation are omitted. The teammate stays at
their last living position. Check the demo before deciding if a follow-up was safe.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert all(a in s for a in MODES) and "cases[list[at]].ranking" in s
    return s


def controls(rows, t, d):
    risk = t["foes"] >= 2
    for name in ("posture", "close", "close_prior", "close_peer", "step"):
        p = t["p_trade"] * t[f"given_{name}_back"] * risk
        for cut in (0.05, 0.08, 0.12):
            ids = pick(t, p >= cut, p)
            for key, sel in [
                ("all", ids),
                ("steps", ids[t["step_close"][ids]]),
                ("gunfire", ids[t["loud"][ids]]),
                ("quiet", ids[~t["loud"][ids]]),
            ]:
                if not len(sel):
                    continue
                x = sel[t["back"][sel]]
                lo, hi = bounds(t["back"][sel], d.series.to_numpy()[t["r"][sel]])
                rows.append(
                    dict(
                        task=key,
                        mode=name,
                        n=len(sel),
                        hits=len(x),
                        false=len(sel) - len(x),
                        forecast=p[sel].mean(),
                        rate=len(x) / len(sel),
                        lo=lo,
                        hi=hi,
                        median=np.median(t["wait"][x]) / 64 if len(x) else np.nan,
                        to_death=np.median(t["exit"][x]) / 64 if len(x) else np.nan,
                        trades=t["trade"][sel].sum(),
                        cut=cut,
                    )
                )


def main():
    d = development()[0]
    with np.load(OUT / "aspenview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        k = np.searchsorted(f["e"], e)
        np.testing.assert_array_equal(f["e"][k], e)
        bits = f["heard"][k, i, 0, ::-1]
    np.testing.assert_array_equal(bits[:, -1], t["steps"])
    rows, cases, answers = [], [], []
    t["p_back"] = t["p_trade"] * t["given_close_back"] * (t["foes"] >= 2)
    for mode, (name, cut) in enumerate([("durable", 0.35), ("late_durable", 0.12), ("back", 0.08), ("convert", 0.25)]):
        p = t["p_" + name]
        good = t[name].astype(bool)
        ids = pick(t, p >= cut, p)
        x = ids[good[ids]]
        delay = t["wait"][x]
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
                trades=int(t["trade"][ids].sum()),
                cut=cut,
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
            if t["step_close"][a]:
                state += " Possible step in the latest eighth."
            if t["loud"][a]:
                state += " Possible gunfire nearby."
            prompt = "Check your next angle and whether a teammate could cover your exit."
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
            for key, title in [("fire", "You fired"), ("wait", "You traded"), ("exit", "You died")]:
                if t[key][a] != 999:
                    out.append(f"{title} +{t[key][a]} ticks")
            if not t["trade"][a]:
                out.append("You did not trade")
            elif t["back"][a]:
                out.append(f"Traded back {t['after'][a]} ticks after your trade")
            elif t["durable"][a]:
                out.append("Lived two more seconds" if t["full_trade"][a] else "Lived to round end")
            if t["trade"][a] and t["after_hurt"][a] != 999:
                out.append(f"Gun damage {t['after_hurt'][a]} ticks after your trade")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if good[a] not in shown:
                shown.add(good[a])
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], ranking, answers[-1]["desc"])
    controls(rows, t, d)
    table = pd.DataFrame(rows)
    print(table.head(4).to_string(index=False))
    table.to_csv(OUT / "aspendeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows[:4]], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "aspen.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
