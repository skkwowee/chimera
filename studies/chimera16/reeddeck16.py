"""First personal exposure of a potential escort. Development review only.

The diagram always shows the selected T and the C4 holder. Only friendly
telemetry at or before the pause and estimated anonymous step bins appear
on the player card. No locations or identities of opponents. Compare
who exchanges gun HP first among nearby escorts with any personal
exchange. Each list counts a round at most once. Results are revealed
separately. No inference about hearing or tactical intent.
"""

import json

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettydeck16 import trails
from leanwarn16 import bounds
from marshview16 import first
from quaydeck16 import MODES as OLD
from quaydeck16 import page as shell

MODES = ["First contact · 35%", "Any contact · 45%", "Take damage · 35%", "Deal damage · 30%"]


def page():
    s = shell()
    for a, b in zip(OLD, MODES, strict=True):
        s = s.replace(f">{a}</option>", f">{b}</option>")
    assert all(f">{label}</option>" in s for label in MODES)
    s = s.replace("Before drawing the C4", "Beside the carrier").replace(
        "Who could cover your plant?", "Can you cover the carrier?"
    )
    s = s.replace(
        "['plant yourself','take gun damage before a plant','fire before a plant','die before a plant']",
        "['you exchange gun damage first','you exchange gun damage','you take gun damage','you deal gun damage']",
    )
    s = s.replace(
        "+' you plant · '+pct(c.reply)+' you take gun damage before a plant'",
        "+' you deal gun damage · '+pct(c.reply)+' you take gun damage'",
    )
    s = s.replace("is the closest teammate.", "has the C4 at pause.")
    assert "you plant" not in s and "is the closest teammate" not in s
    return (
        s[: s.index("<p>You have the C4")]
        + """
<p>You are within 900 game units of the carrier, who is outside a plant zone with the C4 unselected.
The chart shows only you and the carrier. It omits walls and floors.
Gold marks estimate possible steps in eighths of a second, oldest first.
Missing reports resemble silence. The demo cannot tell us what you heard.</p>
<p>Contact means taking or dealing gun damage before a plant within ten seconds.
The first second must pass without your own gunfire, damage exchanged with opponents,
a kill by you, your death or a plant. First contact requires at least two nearby teammates
besides the carrier. You must be the sole first among them and each must pass that first second.</p>
<p>Each list takes one alert per round at the first qualifying pause, choosing the highest estimate then.
Lists overlap. A player can both deal and take damage. Results after reveal include later events through ten seconds.
These examples are for offline review.</p></main>
"""
        + s[s.index("<script>") :]
    )


def main():
    d, h = development()[:2]
    with np.load(OUT / "reedview-local.npz") as f:
        t = dict(f)
    r, j, i = t["r"], t["j"], t["c"]
    assert ((j != i) & (j < 5) & (i < 5)).all()
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        index = np.full((len(d), 10), -1)
        index[f["r"], f["j"]] = np.arange(len(f["j"]))
        k = index[r, j]
        assert k.min() >= 0
        bits = f["bits"][k, :2].reshape(len(r), 8)[:, ::-1]
    np.testing.assert_array_equal(bits[:, 4:].sum(1), t["bins"])
    near = ~t["zone"] & ~t["drawn"] & (t["gap"] <= 900)
    multi = t["n_near"] >= 2
    hp = np.minimum(t["outgoing"], t["lag"])
    event = np.where(hp < t["plant_lag"], hp, 999)
    best = np.full(len(d), 999)
    np.minimum.at(best, r[multi], event[multi])
    tied = np.bincount(r[multi & (event == best[r])], minlength=len(d))
    start = np.full(len(d), 999)
    np.minimum.at(start, r[multi], t["first"][multi])
    won = multi & (start[r] >= 64) & (best[r] < 999) & (event == best[r]) & (tied[r] == 1)
    np.testing.assert_array_equal(won, t["winner"])
    rows, cases, answers = [], [], []
    for mode, (name, cut, lead) in enumerate(
        [("named", 0.35, hp), ("contact", 0.45, hp), ("hit", 0.35, t["lag"]), ("give", 0.30, t["outgoing"])]
    ):
        p = t[name]
        mask = multi if mode == 0 else near
        early = (start[r] if mode == 0 else t["first"]) < 64
        good = won if mode == 0 else (~early & (lead < t["plant_lag"]))
        ids = first(t, seq, mask & (p >= cut), p)
        x = ids[good[ids]]
        assert (lead[x] <= 640).all() and (lead[x] >= 64).all()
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
                median=float(np.median(lead[x]) / 64),
                two=int((lead[x] >= 128).sum()),
                early=int(early[ids].sum()),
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
            prompt = (
                "Would turning here leave the carrier without cover?"
                if t["ahead"][a]
                else "Could you reach a second angle without crossing the carrier’s path?"
            )
            note = f"About {t['route'][a]:.0f} route units to the carrier’s nearer site. "
            note += f"{t['n_near'][a]} nearby teammates including you, apart from the carrier."
            cases.append(
                dict(
                    mode=mode,
                    match=" vs ".join(x.upper() for x in match.pair.split("|")),
                    meta=f"{match['map'].title()} · Round {match['round']} · {match.seconds}s after freeze",
                    play=f"You are {role} with {t['hp'][a]:.0f} HP. {t['count'][a]} vs {t['opp'][a]} alive.",
                    kill=float(t["give"][a]),
                    reply=float(t["hit"][a]),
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
            out = ["Matched" if good[a] else "First second interrupted" if early[a] else "Forecast missed"]
            if mode == 0 and not early[a] and not good[a] and best[s] < 999:
                out.append("Tied first contact" if tied[s] > 1 else "Another teammate made first contact")
            planter = "You planted" if t["planter"][a] == who else "A teammate planted"
            labels = [
                ("shot", "Fired"),
                ("lag", "Took gun damage"),
                ("outgoing", "Dealt gun damage"),
                ("death", "Died"),
                ("plant_lag", planter),
            ]
            events = [(t[key][a], txt) for key, txt in labels if t[key][a] <= 640]
            for tick, txt in sorted(events):
                out.append(f"{txt} +{tick / 64:.2f}s")
            if not events:
                out.append("No recorded gun action, personal death or plant in ten seconds")
            out.append("T won" if match.win else "CT won")
            answers.append(dict(ok=bool(good[a]), desc=" · ".join(out)))
            if mode < 2 and a in (1640, 45556, 54743, 17824, 14433, 58465, 22754, 3588, 19289, 32299, 40630, 20580):
                print(a, cases[-1]["match"], cases[-1]["meta"], role, p[a], gap, note, answers[-1])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "reeddeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "reed.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
