"""Half a second after the first injury, review both friendly headings.

Reproduce the four first-eligible step rules for nonfiring pairs
from keelview. Only show friendly trajectories, no sound direction,
attacker ID or hidden player telemetry. Development replay only.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import MODES as OLD
from jettydeck16 import page as shell
from jettydeck16 import trails
from leanwarn16 import bounds
from refugegrid16 import read

MODES = ["Teammate cue", "Both cues", "Your cue", "Neither cue"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(a, b)
    s = s.replace("Cover the crossing", "After the first hit")
    s = s.replace("Your last two seconds", "Before and after impact").replace("2s AGO", "1.5s AGO")
    s = s.replace("Seconds before pause in half-second steps", "Five moments around the injury")
    s = s.replace("f===4?'Pause':((f-4)/2).toFixed(1)+'s'", "['−1.5s','−1s','−0.75s','Hit · −0.5s','Pause'][f]")
    s = s.replace("Can you cover your teammate’s next move?", "Can you cover your injured teammate?")
    return (
        s[: s.index("<p>First warning")]
        + """
<p>Pause half a second after the injury. Neither you nor the injured teammate fired during
that half second. Each list starts with the first qualifying pause per round.
The step estimate uses an anonymous 1,100-unit radius and removes overlapping friendly activity.
These signals cannot establish what either player heard.</p>
<p>Watch for another gun hit on the injured teammate one to three seconds after the pause,
with no ally damaging the shooter in the next second. You must survive through the new hit.
If either of you fires or you take gun damage before one second, the warning misses.
Short rounds can limit the reply window. The plot omits walls and floors.</p>
</main>
"""
        + s[s.index("<script>") :]
    )


def main():
    d = development()[0]
    z = read()
    with np.load(OUT / "keelview-local.npz") as f:
        t = dict(f)
    r, i, j = t["r"], t["i"], t["j"]
    assert ((i != j) & (i // 5 == j // 5)).all()
    np.testing.assert_array_equal(t["tick"], z["tick"][t["e"]] + t["age"])
    p = t["clean"]
    hit = t["valid"] & (t["lag"] >= 64)
    late = hit & (t["answer"] > 64)
    survived = t["ifall"] > t["lag"]
    ok = late & survived & (t["trigger"] >= 64) & (t["istruck"] >= 64)
    quiet = (t["age"] == 32) & ~t["shot"] & ~t["jshot"]
    frames = np.searchsorted(z["off"], [-64, -32, -16, 0, 32])
    np.testing.assert_array_equal(z["off"][frames], [-64, -32, -16, 0, 32])
    cases, answers, rows = [], [], []
    for mode, (me, allycue) in enumerate([(False, True), (True, True), (True, False), (False, False)]):
        m = quiet & (t["step"] == me) & (t["jstep"] == allycue)
        ids = np.flatnonzero(m)
        ids = ids[np.lexsort((j[ids], t["tick"][ids], r[ids]))]
        k = ids[np.unique(r[ids], return_index=True)[1]]
        if mode == 0:
            assert (len(k), ok[k].sum()) == (97, 14)
        lead = t["lag"][k][ok[k]] / 64
        lo, hi = bounds(ok[k], d.series.to_numpy()[r[k]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[t["age"] == 32])),
                positive=len(np.unique(r[m & ok])),
                n=len(k),
                hits=int(ok[k].sum()),
                false=int((~ok[k]).sum()),
                answered=int((hit[k] & ~late[k]).sum()),
                tooEarly=int((t["lag"][k] < 64).sum()),
                ending=int((ok[k] & ~t["full"][k]).sum()),
                forecast=float(p[k].mean()),
                rate=float(ok[k].mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lead)),
                two=int((lead >= 2).sum()),
            )
        )
        assert 0 < len(lead) < len(k)
        for a in k[np.argsort(-p[k], kind="stable")]:
            u = r[a]
            f = d.iloc[u]
            history = z["x"][t["e"][a], frames]
            track, gap, diff = trails(history[None], 0, i[a], j[a])
            assert abs(gap[-1] - t["gap"][a]) < 0.6
            side = "T" if i[a] < 5 else "CT"
            own = side + str(i[a] % 5 + 1)
            ally = side + str(j[a] % 5 + 1)
            change = round(t["change"][a])
            desc = (
                f"Gap grew by {change} units."
                if change > 0
                else f"Gap closed by {-change} units."
                if change < 0
                else "Gap held steady."
            )
            note = desc + f" You turned {t['turn'][a]:.0f}° in the last half second."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {t['seconds'][a]:.2f}s after freeze",
                    play=f"You are {own}, closest to {ally} ({t['jhp'][a]:.0f} HP).",
                    p=float(p[a]),
                    ally=ally,
                    trails=track,
                    gap=gap,
                    diff=diff,
                    note=note,
                )
            )
            result = ["Target met" if ok[a] else "Miss"]
            if t["trigger"][a] < 64:
                result.append(f"One of you fired +{t['trigger'][a] / 64:.2f}s")
            if t["istruck"][a] < 64:
                result.append(f"You took damage +{t['istruck'][a] / 64:.2f}s")
            if t["valid"][a]:
                result.append(f"{ally} hit +{t['lag'][a] / 64:.2f}s")
                if t["answer"][a] <= 64:
                    who = "You" if t["mine"][a] == t["answer"][a] else "An ally"
                    result.append(f"{who} answered {t['answer'][a] / 64:.2f}s later")
                else:
                    result.append("No answer within 1s" if t["full"][a] else "No answer before round end")
                if not survived[a]:
                    result.append("You died by the hit")
            else:
                result.append("No unique hit on " + ally + " within 3s")
            result.append("T won" if f.win else "CT won")
            answers.append(dict(ok=bool(ok[a]), desc=" · ".join(result)))
            if mode == 0 and a in (730, 7838, 1723):
                print(a, cases[-1]["match"], cases[-1]["meta"], own, ally, p[a], gap, answers[-1])
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "keeldeck.csv", index=False, float_format="%.9f")
    print(report.to_string(index=False))
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "keel.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
