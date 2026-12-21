"""Replay the danger of a trade just after winning a kill, development only.

A half-second after taking damage, the focal player is alive and has
killed an opponent since the injury. At the first eligible clock with
no sampled opponent on screen, split on the estimated step flag. Also
offer the first 30% crossing and all first opportunities. Friendly paths
and public information only. Never serialize a hidden opponent. Results
appear only on reveal. Interpret all labels as retrospective.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from keeldeck16 import MODES as OLD
from keeldeck16 import page as shell
from larchview16 import first, roster
from leanwarn16 import bounds
from refugegrid16 import read

MODES = ["No sight · step", "No sight · no step", "30% or higher", "All first chances"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("After the first hit", "After your kill")
    s = s.replace("Can you cover your injured teammate?", "How exposed are you after the kill?")
    s = s.replace("Review the approach", "Check your movement")
    s = s.replace("qualifying risk", "risk of being traded")
    s = s.replace(
        "c.ally+' is the teammate to review.'", "c.ally ? c.ally+' is the closest teammate.' : 'You are alone.'"
    )
    s = s.replace("'Watch the gap and both aim directions as you scrub.'", "c.prompt")
    s = s.replace("k<2;k++", "k<c.trails.length;k++")
    s = s.replace("=c.gap[f]+' units apart", "=c.ally ? c.gap[f]+' units apart")
    s = s.replace("+'° between aim directions';", "+'° between aim directions' : 'Your path and heading';")
    s = s.replace(
        " calls landed in this list. Median lead on hits was ",
        " players were traded in this list. Median time to death was ",
    )
    s = (
        s[: s.index("<p>Pause half a second")]
        + """
<p>The pause is half a second after a gun injury. You are still alive and have since made a kill.
A trade here means a different opponent kills you within two seconds of your last kill.
The remaining time can be short. Scrub through your path and aim before revealing what happened.</p>
<p>The first two lists split the first opportunity per round with no estimated opponent on screen.
A possible step within 1,100 units in the last half second may have preceded your kill.
Overlapping friendly pulses are excluded. A missing report can look like silence.
Neither screen nor sound is a record of attention. The other lists overlap and show
the first threshold crossing or the first opportunity, regardless of sight.</p>
<p>Only you and your closest living teammate at the pause are shown. The diagram omits walls
and floors. The trails use different time intervals. Check your available cover in the demo.</p>
</main>
"""
        + s[s.index("<script>") :]
    )
    return s


def main():
    z = read()
    with np.load(OUT / "larchview-local.npz") as f:
        t = dict(f)
    d = development()[0]
    data, x = roster(z)
    for k in ("j", "i", "r", "tick", "e"):
        np.testing.assert_array_equal(t[k], data[k])
    p = t["trade_score"]
    keep = t["kill"]
    np.testing.assert_array_equal(keep, np.isfinite(p))
    good = t["traded"]
    k = first(t, keep & ~t["seen"])
    parts = [k[t["step"][k]], k[~t["step"][k]], first(t, p >= 0.3), first(t, keep)]
    assert not np.intersect1d(t["r"][parts[0]], t["r"][parts[1]]).size
    assert [(len(q), good[q].sum()) for q in parts[:3]] == [(360, 85), (799, 81), (225, 105)]
    frames = np.searchsorted(z["off"], [-64, -32, -16, 0, 32])
    np.testing.assert_array_equal(z["off"][frames], [-64, -32, -16, 0, 32])
    r = t["r"]
    rows, cases, answers = [], [], []
    for mode, ids in enumerate(parts):
        lead = t["death"][ids]
        success = good[ids]
        ready = (lead >= 64) & (t["lag"][ids] >= 64) & (t["fire"][ids] >= 64)
        lo, hi = bounds(success, d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(parts[3]),
                n=len(ids),
                hits=int(success.sum()),
                false=int((~success).sum()),
                forecast=float(p[ids].mean()),
                rate=float(success.mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lead[success]) / 64),
                one=int((success & (lead >= 64)).sum()),
                clean=int((success & ready).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            match = d.iloc[r[a]]
            j, i = t["j"][a], t["i"][a]
            assert i < 0 or (i != j and (i // 5 == j // 5))
            traj, gap, diff = trails(x[a, frames][None], 0, j, i if i >= 0 else j)
            if i < 0:
                traj = traj[:1]
            else:
                assert abs(gap[-1] - t["gap"][a]) < 0.51
            side = "T" if j < 5 else "CT"
            own = side + str(j % 5 + 1)
            ally = side + str(i % 5 + 1) if i >= 0 else ""
            seen = "Possible opponent on screen" if t["seen"][a] else "No estimated opponent on screen"
            step = "possible nearby step" if t["step"][a] else "no separate step detected"
            age = t["kill_age"][a] / 64
            prompt = (
                "Where could you break the line while keeping support?"
                if i >= 0
                else "Where could you break the line on your own?"
            )
            note = (
                f"You moved {t['travel'][a]:.0f} units and turned {t['turn'][a]:.0f}° in half a second. {seen}, {step}."
            )
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(s.upper() for s in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {t['seconds'][a]:.2f}s after freeze",
                    play=f"You are {own} on {t['hp'][a]:.0f} HP. Your kill was {age:.2f}s ago.",
                    p=float(p[a]),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=ally,
                    prompt=prompt,
                    note=note,
                )
            )
            out = ["Traded" if good[a] else "No trade"]
            for key, text in (("lag", "Hit"), ("fire", "Fired"), ("death", "Died")):
                if t[key][a] <= 192:
                    out.append(f"{text} +{t[key][a] / 64:.2f}s")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if mode == 0 and a in (1573, 4439):
                print(a, cases[-1], answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "larchdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "larch.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
