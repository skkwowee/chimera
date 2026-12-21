"""When is your first shot likely to come too late?

Development only. Friendly player drill with the estimated absence
of recent visual contact and no personal shot for 24 ticks. Scrub
only the history of two teammates. Competitor identity is used
only in retrospective labels. Predictions assume shared last
friendly observations. No spectator win or enemy pose is shown.
"""

import json

import numpy as np
import pandas as pd
from alderscore16 import observed, review
from beechdeck16 import MODES as OLD
from beechdeck16 import match
from beechdeck16 import page as shell
from cedarview16 import first
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read
from tarndeck16 import role

MODES = ["Hit before firing · 15%", "Same opponent · 40%", "Trade and live · 20%", "Fall without trade · 15%"]


def page():
    s = shell()
    for before, after in zip(OLD, MODES, strict=True):
        s = s.replace(f">{before}</option>", f">{after}</option>")
    s = s.replace("Can you trade and get back to cover?", "Can you get a shot off before you take damage?")
    s = s.replace("After a teammate falls", "Your first shot after a loss")
    s = s.replace(
        "['You fire','Trade','Trade and live','Fire and fall']",
        "['Hit first','Same rival','Trade and live','Linked loss']",
    )
    s = s.replace("Can you still cover your teammate?", "Can you get a shot off before you take damage?")
    s = (
        s[: s.index("<p>Check the two seconds")]
        + """
<p>The clock stops two seconds after the teammate dies or at round end.
Hit first means you take gun damage before shooting, including when you
never shoot. Ties count as firing first. Same rival means you take or
deal gun damage involving the teammate’s killer. A linked loss means
this happens and you die without trading. Someone else may finish you.
Trade and live means you kill the original killer with a gun and stay
alive to the end of this window.</p>
<p>The bars overlap. Review the time between your first shot and first
hit. Each list takes its first qualifying call per round, with delays
from the pause at 64 ticks a second. Compare a similar play from
another series before drawing conclusions. No forecast establishes
what would have happened if you had waited or moved sooner.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "Linked loss" in s and all(v in s for v in MODES)
    return s


def main():
    d = development()[0]
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    z = read()
    r, i, j, e = t["r"], t["i"], t["j"], t["e"]
    allowed = t["blind"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    assert not (allowed & (t["seen"] | t["prev_seen"] | ~t["quiet"])).any()
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        k = np.searchsorted(f["e"], e)
        np.testing.assert_array_equal(f["e"][k], e)
        bits = f["heard"][k, i, :, ::-1]
        np.testing.assert_array_equal(bits[:, 0].sum(1), t["step24"])
        np.testing.assert_array_equal(bits[:, 1].sum(1), t["gun24"])
        cues = bits.reshape(len(e), 6)
    y = observed(t)
    models = review(t, "strict")
    forecasts = [
        models["context"]["hurt"],
        models["fire"]["link"],
        models["double"]["survive"],
        models["double"]["lost"],
    ]
    calls = [
        ("hurt", "incoming", 0.15, "you take damage before firing"),
        ("link", "delay", 0.40, "you deal or take damage involving the same opponent"),
        ("survive", "wait", 0.20, "you trade and stay alive"),
        ("lost", "selfdeath", 0.15, "you fight the same opponent and die without trading"),
    ]
    rows, cases, answers = [], [], []
    for mode, (key, lag, cut, desc) in enumerate(calls):
        p = forecasts[mode]
        good = y[key]
        elig = np.flatnonzero(allowed & (p >= cut))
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
                eligible=len(np.unique(r[allowed])),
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
        similar = match(t, order, d.series.to_numpy()) + len(cases)
        shown = set()
        for a, near in zip(order, similar, strict=True):
            who, ally = i[a], j[a]
            s = e[a]
            entry = d.iloc[r[a]]
            age = int(t["age"][a])
            since = int(t["clock"][a] - t["death"][a])
            assert 1 <= since <= 8
            ticks = [-64, -32, -8, age - 8, age]
            ix = np.searchsorted(z["off"], ticks)
            np.testing.assert_array_equal(z["off"][ix], ticks)
            h = z["x"][s, ix].copy()[None]
            if t["tick"][a] == t["death"][a]:
                h[0, 3, ally] = z["x"][s, np.searchsorted(z["off"], -1), ally]
            assert h[0, 3, ally, 5] > 0 and h[0, 4, ally, 5] == 0
            h[0, 4, ally] = h[0, 3, ally]
            traj, gap, diff = trails(h, 0, who, ally)
            state = "No recent estimated visual contact."
            if t["flash"][a]:
                state += " Check flash impairment."
            elif not t["ready"][a]:
                state += " Check your clip and reload."
            teammate = t["near"][a]
            if teammate >= 0:
                assert teammate != who and teammate != ally and teammate // 5 == who // 5
                prompt = f"{role(teammate)} is about {t['spacing'][a]:.0f} units away. Can you cover each other?"
            else:
                prompt = "You are the last player on your side. Where could you disengage?"
            laws = [float(v[a]) for v in forecasts]
            assert all(0 <= v <= 1 for v in laws)
            if mode == 0:
                st = models["context"]["onset"][a]
                ranking = (
                    f"Chance of taking damage before shooting in the first half second "
                    f"{st[2]:.1%}, later {st[4]:.1%}. "
                    f"No shot or gun damage in the window {st[0]:.1%}."
                )
            elif mode == 1:
                ranking = (
                    f"With separate firing and non-firing cases {p[a]:.1%}. "
                    f"Direct estimate {t['path_link'][a]:.1%}. "
                    f"Using sound and first-shot order {models['context']['link'][a]:.1%}."
                )
            else:
                ranking = (
                    f"Same opponent estimate from the contact model {t['touch_link'][a]:.1%}. "
                    f"Outcome among those cases {t['given_' + key][a]:.1%}. Combined {p[a]:.1%}."
                )
            if t["opening"][a]:
                state += " A sightline might open in 0.25s at this speed. Check the walls."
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
                    note=f"You turned {t['turn'][a]:.0f}° in 0.125 seconds. What cover could you reach?",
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
            if y["hurt"][a]:
                result.append("Hit before your shot" if t["fire"][a] < 999 else "Hit without firing")
            if y["link"][a]:
                result.append("Damage involved the same opponent")
            elif y["contact"][a]:
                result.append("Damage involved only other opponents")
            if not t["risk"][a]:
                result.append("You survived the window")
            if z["remaining"][s] < age - since + 128:
                result.append("Round ended early")
            result.append("T won" if entry.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(result)))
            if good[a] not in shown or a in (846, 8280, 17195, 18733, 16297):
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
    table.to_csv(OUT / "alderdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "alder.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
