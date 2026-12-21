"""Review friendly movement and subsequent involvement in gunfights.

The card uses shared friendly telemetry and approximate step messages.
All event-specific facts are in a separate answer, hidden until reveal.
One call per round per overlapping list. Claims are descriptive.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from tarndeck16 import MODES as OLD
from tarndeck16 import page as shell
from tarndeck16 import role
from tarnview16 import take

MODES = ["Both involved · 30%", "One involved · 40%", "Gun damage · 45%", "Same opponent · 10%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    s = s.replace("The next two seconds", "Playing together").replace(
        "Can you cover each other?", "One player or both?"
    )
    s = (
        s[: s.index(" el('path').textContent")]
        + """
 el('path').textContent='Both '+pct(c.joint)+' · One '+pct(c.solo)+' · Neither or too early '+pct(1-c.joint-c.solo);
 el('estimate').textContent=pct(c.p)+' '+['both involved','one involved','gun damage for either',
 'both exchange damage with the same opponent'][c.mode];
 el('base').textContent=c.ally+' has possible steps in '+c.bins+' of the last four bins. '+c.state;
"""
        + s[s.index(" el('ally').textContent") :]
    )
    s = (
        s[: s.index("<p>One of you")]
        + """
<p>One of you is the other's nearest teammate at the pause. Only friendly movement is shown.
Walls and elevation are omitted. Gold marks represent possible step reports near you in
eighths of a second. Team information is assumed shared. Missing messages can resemble silence.</p>
<p>Involvement means firing a gun, dealing or taking gun damage within eight seconds.
A hit can involve a player who never gets to shoot. Same opponent requires each player's first
gun damage exchange with a common opponent to occur within two seconds of the other's.
The call misses if either fires, exchanges opposing damage, kills an opponent or dies
before a full second. A round ending early can limit the opportunity to respond.</p>
<p>Each list uses its first call per round. Lists overlap. Lead measures time to the pair's
first tracked activity on matches. The team win estimate after reveal uses only the information
available to this friendly model at the pause. It cannot say what a different decision would do.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "c.pick" not in s and all(a in s for a in MODES)
    return s


def reveal(t, a, ok):
    out = ["Matched" if ok else "Miss"]
    if t["earliest"][a] < 64:
        out.append(f"Early activity +{t['earliest'][a] / 64:.2f}s")
    log = []
    for member in ("i", "j"):
        player = role(t[member][a])
        for k, label in [
            ("shot", "fired"),
            ("deal", "dealt gun damage"),
            ("hurt", "took gun damage"),
            ("dead", "died"),
        ]:
            tick = t[member + k][a]
            if tick <= 512:
                log.append((tick, player + " " + label))
    for tick, event in sorted(log):
        out.append(f"{event} +{tick / 64:.2f}s")
    if not log:
        out.append("Neither fired or exchanged gun damage in the window")
    if t["linked_tick"][a] <= 512:
        out.append(f"Same opponent within two seconds at +{t['linked_tick'][a] / 64:.2f}s")
    elif t["cross_tick"][a] <= 512:
        out.append("Same opponent, more than two seconds apart")
    if not t["full"][a]:
        out.append("Round shortened the window")
    out.append(f"Your team’s pre-call win estimate {t['friendly_win'][a]:.0%}")
    return out


def main():
    d, h = development()[:2]
    with np.load(OUT / "umberview-local.npz") as f:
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
    impact = t["earliest"]
    onset = impact >= 64
    ip = t["ipress"] <= 512
    jp = t["jpress"] <= 512
    linked = t["linked_tick"] <= 512
    rows, cases, answers = [], [], []
    targets = [
        ("shape_joint", 0.30, onset & ip & jp, q),
        ("shape_single", 0.40, onset & (ip ^ jp), q),
        ("shape_clash", 0.45, onset & (np.minimum(t["iclash"], t["jclash"]) <= 512), q),
        ("shape_linked", 0.10, onset & linked, q),
    ]
    np.testing.assert_allclose(t["shape_joint"][q] + t["shape_single"][q], t["shape_press"][q])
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
                linked=int(linked[x].sum()),
                both_shot=int(((t["ishot"][x] <= 512) & (t["jshot"][x] <= 512)).sum()),
                win=float(t["friendly_win"][ids].mean()),
                won=int((d.win.to_numpy()[r[ids]] == (i[ids] < 5)).sum()),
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
                    bins=int(t["jbins"][a]),
                    joint=float(t["shape_joint"][a]),
                    solo=float(t["shape_single"][a]),
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=role(ally),
                    prompt="Would your teammate be able to respond if you moved now?",
                    note=f"Your gap changed from {gap[0]} to {gap[-1]} units in two seconds. Check the route.",
                )
            )
            out = reveal(t, a, good[a])
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if a in (18173, 81172, 42639, 76341, 31265, 22343, 98690, 90697, 16179):
                print(a, mode, cases[-1]["match"], cases[-1]["meta"], role(who), p[a], gap, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "umberdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "umber.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
