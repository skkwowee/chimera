"""Two-player contact replay with shot timing after first gun damage.

Preplant development only. Anonymous step reports and friendly paths
are shown before reveal. No opposing telemetry on the player card.
Answer text distinguishes a shot, damage to the same opponent and a
trade kill. Shot timing alone cannot establish a deliberate response.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from marshview16 import first
from reeddeck16 import MODES as OLD
from reeddeck16 import page as shell

MODES = ["Pair contact · 50%", "Partner fires · 15%", "No follow-up shot · 40%", "Same opponent · 5%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("Beside the carrier", "One second to help").replace(
        "Can you cover the carrier?", "Who can take the next shot?"
    )
    s = s.replace(
        "['you exchange gun damage first','you exchange gun damage','you take gun damage','you deal gun damage']",
        "['contact for either of you','partner fires within 1s',"
        "'no partner shot within 1s','partner hits the same opponent']",
    )
    s = s.replace(
        "+' you deal gun damage · '+pct(c.reply)+' you take gun damage'",
        "+' clear first exchange · '+pct(c.reply)+' exchange followed by partner fire'",
    )
    s = s.replace(
        "Check whether your teammate could cover the same angle from their position.",
        "Check the demo for a clear line from the other player’s position.",
    )
    assert "you deal gun damage" not in s and "first contact among" not in s
    s = s.replace("Median lead to the predicted event on matches was ", "Median lead on matches was ")
    return (
        s[: s.index("<p>You are within")]
        + """
<p>You are within 900 game units of the C4 carrier, who is outside a plant zone with another item out.
Only friendly movement is shown. Walls and elevation are omitted. Gold marks estimate possible steps
near you in each eighth of a second. Missing reports resemble silence. Hearing remains unknown.</p>
<p>Contact means either of you takes or deals gun damage. Both players need one second of lead
without gunfire of their own, damage exchanged with opponents, a personal kill, death or plant.
A clear first exchange requires one identifiable first participant and one opponent. Follow-up lists require this.
Partner means the other member of the pair. A shot need not be aimed at the same opponent.</p>
<p>All percentages are from the pause. Follow-up outcomes require contact first. Look for the next
64 ticks after contact, stopping before a plant, at round end or ten seconds from pause, whichever comes first.
For no shot, lead is to contact. A shortened window may count as no shot. A partner may already have been firing.
Each list includes one alert per round and lists overlap.</p></main>
"""
        + s[s.index("<script>") :]
    )


def reveal(t, a, good):
    early = t["earliest"][a] < 64
    out = ["Matched" if good else "First second interrupted" if early else "Forecast missed"]
    clock = t["impact"][a]
    if early:
        out.append(f"First tracked event +{t['earliest'][a] / 64:.2f}s")
    if clock <= 640:
        if t["who"][a] < 0:
            out.append(f"Both in contact +{clock / 64:.2f}s")
        else:
            escort = t["who"][a] == t["j"][a]
            lead = "You" if escort else "Carrier"
            partner = "Carrier" if escort else "You"
            out.append(f"{lead} in contact +{clock / 64:.2f}s")
            if t["counterpart"][a] < 0:
                out.append("Ambiguous first exchange")
            else:
                if t["prior"][a]:
                    out.append("Partner already fired in the second through contact")
                log = []
                if t["reply"][a] > 64:
                    out.append("No partner shot in the observed follow-up")
                for key, msg in [
                    ("reply", partner + " fired"),
                    ("return_lag", partner + " hit the same opponent"),
                    ("died", lead + " died"),
                    ("teammate_died", partner + " died"),
                    (
                        "kill",
                        partner + " traded the kill"
                        if t["lost"][a] < t["kill"][a]
                        else partner + " killed the opponent",
                    ),
                ]:
                    delay = t[key][a]
                    if delay <= 64:
                        log.append((delay, msg))
                for dt, msg in sorted(log):
                    out.append(f"{msg} {dt / 64:.2f}s after contact")
                if clock + 64 > t["limit"][a]:
                    out.append(f"Follow-up limited to {(t['limit'][a] - clock) / 64:.2f}s")
    else:
        out.append("No gun damage involving either player in the forecast window")
    if t["plant_lag"][a] <= 640:
        out.append(f"Team planted +{t['plant_lag'][a] / 64:.2f}s")
    return out


def main():
    d, h = development()[:2]
    with np.load(OUT / "shoalview-local.npz") as f:
        t = dict(f)
    r, j, i = t["r"], t["j"], t["c"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    assert ((j != i) & (j < 5) & (i < 5)).all()
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        index = np.full((len(d), 10), -1)
        index[f["r"], f["j"]] = np.arange(len(f["j"]))
        k = index[r, j]
        assert k.min() >= 0
        bits = f["bits"][k, :2].reshape(len(r), 8)[:, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["bins"])
    near = ~t["zone"] & ~t["drawn"] & (t["gap"] <= 900)
    impact = t["impact"]
    clash = (t["earliest"] >= 64) & (impact <= 640)
    unique = clash & (t["counterpart"] >= 0)
    joined = unique & (t["reply"] <= 64)
    back = unique & (t["return_lag"] <= 64)
    trade = unique & (t["lost"] < t["kill"]) & (t["kill"] <= 64)
    alone = unique & ~joined
    assert np.allclose(t["factor_unique"], t["factor_joined"] + t["factor_alone"])
    assert np.all(t["factor_joined"] <= t["factor_unique"] + 1e-8)
    rows, cases, answers = [], [], []
    targets = [
        ("factor_clash", 0.50, clash, impact),
        ("factor_joined", 0.15, joined, impact + t["reply"]),
        ("factor_alone", 0.4, alone, impact),
        ("factor_back", 0.05, back, impact + t["return_lag"]),
    ]
    for mode, (name, cut, good, lead) in enumerate(targets):
        p = t[name]
        ids = first(t, seq, near & (p >= cut), p)
        x = ids[good[ids]]
        assert (lead[x] <= 640).all() and (lead[x] >= 64).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(seq[near])),
                n=len(ids),
                hits=len(x),
                false=len(ids) - len(x),
                forecast=float(p[ids].mean()),
                rate=len(x) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lead[x]) / 64),
                two=int((lead[x] >= 128).sum()),
                early=int((t["earliest"][ids] < 64).sum()),
                clash=int(clash[ids].sum()),
                fire=int(joined[ids].sum()),
                new_fire=int((joined & ~t["prior"])[ids].sum()),
                same=int(back[ids].sum()),
                trades=int(trade[ids].sum()),
                censored_hits=int((impact[x] + 64 > t["limit"][x]).sum()),
            )
        )
        for a in ids[np.argsort(-p[ids], kind="stable")]:
            s = r[a]
            match = d.iloc[s]
            who, ally = j[a], i[a]
            traj, gap, diff = trails(h, s, who, ally)
            assert abs(gap[-1] - t["gap"][a]) < 0.51
            role = "T" + str(who + 1)
            friend = "T" + str(ally + 1)
            state = (
                "Both guns appear ready."
                if t["armed"][a] and t["holder_ready"][a]
                else ("Your gun may need time." if not t["armed"][a] else "The carrier may need time.")
            )
            prompt = (
                "If you make contact first, can the carrier follow?"
                if t["ahead"][a]
                else "Could you answer a shot at the carrier?"
            )
            note = f"{state} Your gap changed from {gap[0]} to {gap[-1]} units in two seconds."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {match.seconds}s after freeze",
                    play=f"You are {role} with {t['hp'][a]:.0f} HP. {t['count'][a]} vs {t['opp'][a]} alive.",
                    kill=float(t["factor_unique"][a]),
                    reply=float(t["factor_joined"][a]),
                    p=float(p[a]),
                    cues=bits[a].astype(int).tolist(),
                    trails=traj,
                    gap=gap,
                    diff=diff,
                    ally=friend,
                    prompt=prompt,
                    note=note,
                )
            )
            out = reveal(t, a, good[a])
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if (mode == 0 and a in (24640, 54743, 4064, 13303, 15324, 13528)) or (mode == 1 and a == 24643):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, p[a], gap, note, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "shoaldeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "shoal.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
