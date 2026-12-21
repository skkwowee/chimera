"""Preplant pair review. Shared telemetry only before reveal.

One first alert per round in each overlapping list. The role forecast is
the estimated joint probability that the selected player is hit first
within eight seconds with a full second before either member's activity.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from shoaldeck16 import MODES as OLD
from shoaldeck16 import page as shell
from tarnview16 import take

MODES = ["First hit · 25%", "No team hit · 30%", "Unanswered death · 20%", "Partner shoots · 15%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("One second to help", "The next two seconds").replace(
        "Who can take the next shot?", "Can you cover each other?"
    )
    s = (
        s[: s.index(" el('path').textContent")]
        + """
 el('path').textContent=c.state;
 el('estimate').textContent=pct(c.p)+' '+['first hit on '+c.pick,
 'hit without a team answer','death without a team answer','hit followed by a partner shot'][c.mode];
 el('base').textContent=c.ally+' is your review partner.';
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = (
        s[: s.index("<p>You are within")]
        + """
<p>One of you is the other's nearest teammate. Both passed a recent activity filter.
Only friendly tracks are shown. Walls and elevation are omitted. Gold marks show possible step
reports near you. This review assumes shared friendly telemetry. A missing report can look
like silence. Hearing and intent are unknown.</p>
<p>Each probability starts at the pause and requires a unique first incoming gun hit on one
of you within eight seconds. If either of you fires, exchanges damage, dies or kills an opponent
before one second, the call misses. First hit names a player only in an exploratory subset
over 900 units apart with step reports near just one of you in the past half second.</p>
<p>After impact, count two seconds or until round end. A team answer means gun damage to
the initial attacker by any teammate other than the victim. Death can be from any source.
A partner shot can be at anyone. A short round may leave no chance to answer.
Lists overlap and include the first call per round. Lead is measured to the first hit.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "C4" not in s and "carrier" not in s and all(a in s for a in MODES)
    return s


def role(i):
    return ("CT" if i >= 5 else "T") + str(i % 5 + 1)


def reveal(t, a, ok):
    out = ["Matched" if ok else "Miss"]
    if t["earliest"][a] < 64:
        out.append(f"Early activity +{t['earliest'][a] / 64:.2f}s")
    if t["impact"][a] > 512:
        return out + ["Neither took gun damage within eight seconds"]
    if t["src"][a] < 0:
        return out + ["Ambiguous first hit"]
    v = role(t["victim"][a])
    mate = role(t["partner"][a])
    out.append(f"{v} hit +{t['impact'][a] / 64:.2f}s")
    if t["prior"][a]:
        out.append(f"{mate} already fired in the second through impact")
    if t["same"][a]:
        out.append("Team hit attacker in the second through impact")
    log = []
    for key, event in [
        ("died", v + " died"),
        ("reply", mate + " fired"),
        ("answer", mate + " hit attacker"),
        ("trade", mate + " traded"),
        ("self_defense", v + " hit attacker"),
        ("mate_dead", mate + " died"),
    ]:
        if t[key][a] <= 128:
            log.append((t[key][a], event))
    if t["aid"][a] < t["answer"][a]:
        log.append((t["aid"][a], "Team hit attacker"))
    for dt, event in sorted(log):
        out.append(f"{event} {dt / 64:+.2f}s relative to impact")
    if t["aid"][a] > 128:
        out.append("No further team hit on attacker")
    if t["earliest"][a] >= 64 and not t["full"][a]:
        out.append("Round shortened follow-up")
    return out


def main():
    d, h = development()[:2]
    with np.load(OUT / "tarnview-local.npz") as f:
        t = dict(f)
    r, i, j = t["r"], t["i"], t["j"]
    seq = t["seq"]
    assert ((i < j) & (i // 5 == j // 5)).all()
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        index = np.full((len(d), 10), -1)
        index[f["r"], f["j"]] = np.arange(len(f["j"]))
        k = index[r, i]
        assert k.min() >= 0
        bits = f["bits"][k, :2].reshape(len(r), 8)[:, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["ibins"])
    q = t["both_quiet"]
    far = q & (t["gap"] > 900) & ((t["ibins"] > 0) ^ (t["jbins"] > 0))
    valid = (t["src"] >= 0) & (t["earliest"] >= 64)
    nobody = valid & (t["aid"] == 999)
    impact = t["impact"]
    rows, cases, answers = [], [], []
    targets = [
        ("named", 0.25, valid & (t["pick"] == t["victim"]), far),
        ("nobody", 0.30, nobody, q),
        ("orphan", 0.20, nobody & (t["died"] <= 128), q),
        ("joined", 0.15, valid & (t["reply"] <= 128), q),
    ]
    for mode, (name, cut, good, mask) in enumerate(targets):
        p = t[name]
        ids = take(t, mask & (p >= cut), p)
        x = ids[good[ids]]
        assert (impact[x] >= 64).all() and (impact[x] <= 512).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[mask])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(impact[x]) / 64),
                two=int((impact[x] >= 128).sum()),
                early=int((t["earliest"][ids] < 64).sum()),
                censored=int((~t["full"][x]).sum()),
                prior=int(t["prior"][x].sum()),
                trades=int((t["trade"][ids] <= 128).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = r[a]
            match = d.iloc[s]
            who, ally = i[a], j[a]
            traj, gap, diff = trails(h, s, who, ally)
            assert abs(gap[-1] - t["gap"][a]) < 0.51
            state = (
                "Both guns appear ready."
                if t["iready"][a] and t["jready"][a]
                else "Check weapon readiness before swinging."
            )
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {match.seconds}s after freeze",
                    play=f"You are {role(who)}. {t['team_size'][a]} vs {t['opp'][a]} alive.",
                    state=state,
                    pick=role(t["pick"][a]),
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt="Could either of you cover the other’s next peek?",
                    note=f"Your gap changed from {gap[0]} to {gap[-1]} units in two seconds. Check the route.",
                )
            )
            out = reveal(t, a, good[a])
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if a in (107922, 94135, 48976, 25340, 102278, 53274, 58588, 15499, 43653, 4809):
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], role(who), p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "tarndeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "tarn.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
