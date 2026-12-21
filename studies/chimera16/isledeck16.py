"""Unanswered-hit review from the perspective of a living player.

First alert in each player-round per list. Anonymous sound proxies
are approximate and cannot establish perception. Show friendly spacing
and own yaw only, withholding all outcomes until reveal. Do not include
the source position, direction or identity in the local page.
"""

import json

import numpy as np
import pandas as pd
from havendeck16 import MODES as OLD
from havendeck16 import page as spacing
from history16 import OUT, development
from isleview16 import labels
from leanwarn16 import bounds

MODES = ["Wide-radius cue", "Possible step too", "Ally fired nearby", "Turned after cue"]


def page():
    s = spacing()
    for a, b in zip(OLD, MODES, strict=True):
        # An earlier label contains "Possible step" as a prefix. Match the complete option.
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("CARRIER REVIEW", "PLAYER REVIEW").replace("The return shot", "Who can answer?")
    s = s.replace("Did your spacing change before the crossing?", "How did your angle and spacing change?")
    s = (
        s[: s.index("<p>First call")]
        + """
<p>First warning at 20% risk per player and round in each list. Look for a unique first gun hit on you
within three seconds with no teammate damaging the shooter in the next second.
An early round ending can leave less time to reply.</p>
<p>The first two lists use a possible wide-radius sound during the last half second.
The third uses nearby friendly gunfire between half and one second ago.
The fourth uses a wide-radius cue in that earlier window and at least a 20° turn since.
These demo signals cannot establish what anyone heard. Lists overlap.
The roster stays fixed at pause. Distances ignore walls and elevation changes along the path.</p>
</main>
"""
        + s[s.index("<script>") :]
    )
    return (
        s[: s.index(" el('check').textContent")]
        + """
 el('check').textContent=c.note;
"""
        + s[s.index(" el('outcome').textContent") :]
    )


def main():
    d, h = development()[:2]
    with np.load(OUT / "isleview-local.npz") as f:
        t = dict(f)
    r, i = t["r"], t["i"]
    p = t["risk"]
    np.testing.assert_allclose(p, t["hit"] * (1 - t["reply"]))
    y, q = labels(d, t)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    cases = []
    answers = []
    rows = []
    tests = [t["loud"], t["loud"] & t["step"], t["old_shot"], t["earlier"] & (t["turn"] >= 20)]
    for mode, test in enumerate(tests):
        picks = np.flatnonzero(test & (p >= 0.2))
        order = np.lexsort((r[picks], seq[picks]))
        picks = picks[order]
        ids = picks[np.unique(seq[picks], return_index=True)[1]]
        ok = y["none"][ids]
        lo, hi = bounds(ok, d.series.to_numpy()[r[ids]])
        wait = q["lag"][ids][ok] / 64
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[test])),
                total=len(np.unique(seq)),
                n=len(ids),
                hits=int(ok.sum()),
                false=int((~ok).sum()),
                answered=int(y["help"][ids].sum()),
                died=int(y["death"][ids].sum()),
                won=int(y["win"][ids].sum()),
                forecast=float(p[ids].mean()),
                rate=float(ok.mean()),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(wait)),
                second=int((wait >= 1).sum()),
            )
        )
        assert 0 < ok.sum() < len(ids)
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            u, j = r[a], i[a]
            f = d.iloc[u]
            team = "T" if j < 5 else "CT"
            history = h[u, -5:]
            roster = np.flatnonzero(history[-1, :, 5] > 0)
            mates = roster[(roster // 5 == j // 5) & (roster != j)]
            gap = np.linalg.norm(history[:, :, :3] - history[:, j, None, :3], axis=2)
            assert len(mates) + 1 == t["count"][a]
            assert abs(gap[-1, mates].min(initial=9000) - t["closest"][a]) < 0.02
            slots = [
                dict(name=team + str(k % 5 + 1), self=False, dist=np.rint(gap[:, k]).astype(int).tolist())
                for k in mates
            ]
            note = f"You turned {t['turn'][a]:.0f}° over the last half second."
            if t["brake"][a]:
                note += " You slowed sharply."
            if t["step"][a]:
                note += " Possible step cue."
            cases.append(
                dict(
                    mode=mode,
                    slots=slots,
                    max=max([600] + [max(v["dist"]) for v in slots]),
                    match=" vs ".join(k.upper() for k in f.pair.split("|")),
                    meta=f"{f['map'].title()} · Round {f['round']} · {f.seconds:.0f}s after freeze",
                    play=f"You are {team}{j % 5 + 1}. Living teammates at pause · {len(mates)}.",
                    p=float(p[a]),
                    hit=float(t["hit"][a]),
                    reply=float(t["reply"][a]),
                    note=note,
                )
            )
            text = "No unique first hit within 3s"
            if y["hit"][a]:
                text = f"Hit +{q['lag'][a] / 64:.2f}s"
                if y["help"][a]:
                    text += f" · Ally answered {q['reply'][a] / 64:.2f}s later"
                else:
                    text += " · No answer within 1s"
            if y["death"][a]:
                text += " · You died within 3s"
            answers.append(dict(ok=bool(y["none"][a]), desc=text + (" · T won" if f.win else " · CT won")))
            if mode == 0 and a in (55198, 88793, 158876):
                print(cases[-1], answers[-1])
    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv(OUT / "isledeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "isle.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
