"""Pre-contact decisions for a helper beside a newly injured teammate.

The helper has not fired for half a second and has no recent estimated
sight. Use through-pause friendly information plus anonymous sound proxies.
Only the two allied paths are shown. Lists overlap. Keep the earliest
qualifying call per round and the highest score on a tied clock. Within
each list choose the closest different-series comparison with different
anonymous sound presence when available. No outcome in matching.
"""

import json

import numpy as np
import pandas as pd
from arborscore16 import pick
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from mapledeck16 import MODES as OLD
from mapledeck16 import page as shell
from refugegrid16 import read
from scipy.spatial.distance import cdist
from tarndeck16 import role

MODES = ["Any exchange · 45%", "Later exchange · 30%", "Answer the hit · 25%", "Sight opens · 25%"]


def page():
    s = shell()
    for before, after in zip(OLD, MODES, strict=True):
        s = s.replace(f">{before}</option>", f">{after}</option>")
    s = s.replace("Covering a teammate", "Before you see contact")
    s = s.replace("Can you cover the teammate who took a hit?", "Can you help before you’re exposed?")
    s = s.replace("POSSIBLE STEPS · 0.375s", "POSSIBLE SOUNDS · 0.5s")
    s = s.replace("repeat(3,1fr)", "repeat(4,1fr)").replace(
        "#pulse i:nth-child(2){margin-right:5px}", "#pulse .shot.active{background:#8fc5fa}"
    )
    s = s.replace("Possible footsteps over three bins", "Possible steps above and gunfire below")
    s = s.replace(
        "<small>Earlier</small><small></small><small>Latest</small>",
        "<small>−0.5s</small><small>Steps above · Gunfire below</small><small>Now</small>",
    )
    s = s.replace(
        "c.cues.map(b=>b?'<i class=\"active\"></i>':'<i></i>')",
        "c.cues.map((b,j)=>'<i class=\"'+(b?'active ':'')+(j>=4?'shot':'step')+'\"></i>')",
    )
    s = s.replace(
        "g.hits+' of '+g.n+' matched. Mean '",
        "g.hits+' of '+g.n+' matched, '+g.false+' missed. Called in '+g.n+' of '+g.eligible+' eligible rounds. Mean '",
    )
    s = (
        s[: s.index("<p>Pause on a teammate")]
        + """
<p>Pause the instant an ally takes gun damage and survives. You have not fired in half a
second and have no estimated sight of a rival at the last three samples. Scrub the
two friendly paths to check your angle and spacing. Your aim at pause points up.
Check walls and height in the demo. Gold and blue bars show possible steps and
gun reports in four eighths of a second, excluding bins with a matching friendly
source nearby. They cannot establish what you heard.</p>
<p>Compare forecasts to see how sound estimates change the model. A similar play comes
from another series and favors a different sound pattern. The comparison cannot
establish the effect of hearing a cue or taking a different action.</p>
<p>Exchange means your first gun damage dealt or received within two seconds or
by round end. Later requires that exchange after tick 32 and no shot through tick 16.
Answer means you hit the original attacker before taking damage. Sight opens means
your first estimated view of any opponent on ticks 24–64 in eight-tick samples,
by the time you shoot or take damage. Time runs at 64 ticks per second. The first
qualifying case per round enters each list. Lists overlap.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "j>=4?'shot'" in s and all(v in s for v in MODES)
    return s


def neighbours(t, idx, series):
    def a(key):
        return t[key][idx].astype(float)

    x = np.c_[
        a("health") / 50,
        a("ally_hp") / 50,
        a("velocity") / 150,
        a("turn").clip(max=60) / 30,
        a("gap") / 350,
        a("approach") / 30,
        a("aim") / 45,
        a("ready"),
        a("line"),
        a("allies") / 2,
        a("foes") / 2,
        a("ally_seen"),
        a("ally_shots"),
    ]
    cost = cdist(x, x)
    g = series[t["r"][idx]]
    different = g[:, None] != g
    sound = (a("loud32") > 0) + 2 * (a("step32") > 0)
    varied = different & (sound[:, None] != sound)
    cost[~np.where(varied.any(1)[:, None], varied, different)] = np.inf
    near = cost.argmin(1)
    assert (g[near] != g).all()
    return near


def main():
    d = development()[0]
    with np.load(OUT / "spruceview-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    assert ((i != j) & (i // 5 == j // 5) & t["ally_live"]).all() and not t["age"].any()
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        k = np.searchsorted(f["ep"], e)
        np.testing.assert_array_equal(f["ep"][k], e)
        bins = f["sound"][k, i, :, :4]
        np.testing.assert_array_equal(bins[:, 0].sum(1), t["step32"])
        np.testing.assert_array_equal(bins[:, 1].sum(1), t["loud32"])
        cues = (bins > 0).reshape(len(e), 8)
    calls = [
        ("contact", "exchange", 0.45, "chance of exchanging damage"),
        ("warning", "exchange", 0.30, "chance of a later exchange"),
        ("help", "answer", 0.25, "chance of hitting back before taking damage"),
        ("late_open", "reveal", 0.25, "chance of sight opening on ticks 24–64 before or at contact"),
    ]
    rows, cases, answers = [], [], []
    ticks = [-64, -32, -16, -8, 0]
    ix = np.searchsorted(z["off"], ticks)
    np.testing.assert_array_equal(z["off"][ix], ticks)
    for mode, (key, lag, cut, desc) in enumerate(calls):
        p = t[("tree_" if mode < 2 else "p_") + key]
        ref = t[("muted_" if mode < 2 else "base_") + key]
        good = t[key]
        ids = pick(t, p >= cut, p)
        x = ids[good[ids]]
        delay = t[lag][x]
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
                one=int((delay > 64).sum()),
                half=int((delay > 32).sum()),
                win=int(t["win"][ids].sum()),
                opened=int(t["opened"][ids].sum()),
                traded=int(t["trade"][ids].sum()),
                safe=int(t["safe"][ids].sum()),
            )
        )
        order = ids[np.argsort(-p[ids], kind="stable")]
        similar = neighbours(t, order, d.series.to_numpy()) + len(cases)
        shown = set()
        for a, near in zip(order, similar, strict=True):
            who, ally = i[a], j[a]
            s = e[a]
            match = d.iloc[r[a]]
            h = z["x"][s, ix][None]
            assert (h[0, :, [who, ally], 5] > 0).all()
            traj, gap, diff = trails(h, 0, who, ally)
            state = "No recent estimated visual contact."
            if t["flash"][a]:
                state += " Check for flash impairment."
            if not t["ready"][a]:
                state += " Check your clip and reload."
            if t["approach"][a] > 8:
                prompt = "As you close the gap, where could you stop with cover?"
            elif t["approach"][a] < -8:
                prompt = "As you pull away, can you still cover your teammate’s exit?"
            else:
                prompt = "Which angle could you hold without crossing your teammate’s line?"
            note = f"You moved at about {t['velocity'][a]:.0f} units/s "
            note += f"and turned {t['turn'][a]:.0f}° over the last eighth of a second."
            refname = "Without the sound inputs" if mode < 2 else "Simpler model"
            ranking = f"With cue estimates {p[a]:.1%}. {refname} {ref[a]:.1%}."
            seconds = (t["clock"][a] - z["start"][s]) / 64
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    labels=[f"{v / 64:+.3f}s" for v in ticks[:4]] + ["Impact"],
                    near=int(near),
                    forecast=desc,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {role(who)} with {t['health'][a]:.0f} HP. {role(ally)} just took a hit.",
                    state=state,
                    p=float(p[a]),
                    cues=cues[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt=prompt,
                    live=True,
                    note=note,
                )
            )
            out = []
            for name, title in [
                ("reveal", "Possible sight"),
                ("fire", "You fired"),
                ("incoming", "You took a hit"),
                ("outgoing", "You hit"),
                ("answer", "You hit the attacker"),
                ("exit", "You died"),
                ("loss", "Teammate died"),
            ]:
                if t[name][a] != 999:
                    out.append((t[name][a], f"{title} +{t[name][a]} ticks"))
            result = [v for _, v in sorted(out)]
            if t["exit"][a] == 999:
                result.append("You survived the window")
            if z["remaining"][s] < 128:
                result.append("Round ended early")
            result.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(result)))
            if good[a] not in shown or a in (5802, 7011):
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
    table.to_csv(OUT / "sprucedeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "spruce.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
