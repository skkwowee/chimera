"""Lepidocrocite. Review a pair at risk of reciprocal damage.

Select the top reciprocal pair with at least .02 initial mass.
A third player may kill either opponent. Named and Initial predict
which player alone will die to opposing gunfire. One asks only
whether exactly one falls. Lead is measured to the gun death,
before confirmation of the other player's status.
Strict development spectators only.
"""

import json

import numpy as np
import pandas as pd
from akaganeitedeck16 import CACHE, local, name, times
from akaganeitedeck16 import page as template
from lepidocrociteduel16 import collapse, move
from lepidocrocitescore16 import (
    FILE,
    OUT,
    PRICE,
    TEMPO,
    development,
    injury,
    match,
    order,
    person,
    projected,
    read,
    selected,
)


def page():
    s = template().replace("Akaganeite", "Lepidocrocite").replace("Who takes damage?", "Will just one of them fall?")
    s = s.replace("Check each player after a kill", "Compare the two players in gold")
    return (
        s[: s.index("<p>Start 250")]
        + """<p>Pause 250 ms after the first reading. Gold marks the pair with
the strongest reciprocal risk above the screening threshold. Score enemy gun deaths up to 1.5 seconds
after the original kill or until round end. One asks whether exactly one of the two will fall.
Adjusted asks the same question with a correction for how likely they are to hit each other.
This correction was chosen after seeing the results. Named also predicts which player.
Initial calls the original killer as the one who falls.
Anyone on the other team can cause the death. Remaining free of enemy gun deaths does not guarantee
survival. Each list keeps its first qualifying call per round. The round estimate uses the earlier
kill and survival model. For offline spectator review only.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z = read()
    m = z["dt"] == 16
    ix = np.flatnonzero(m)
    frame = development()[0].iloc[z["r"][m]]
    slots = local(z)[m]
    y, t, hp = injury(z)
    actual = person(y[m])
    t = t[m]
    hp = hp[m]
    death = times(z)[m, 1].reshape(-1, 2, 5, 5)
    dead = np.concatenate([death[:, 1].min(2), death[:, 0].min(1)], 1)
    np.testing.assert_array_equal(dead < 999, actual["lost"] > 0)
    tempo = selected(TEMPO, z, "strict", m, ["tempo"])["tempo"]
    pred = person(tempo)
    odds = selected(PRICE, z, "strict", m, ["ferberite"])["ferberite"]
    cross = selected(FILE, z, "strict", m, ["context"])["context"][:, 160:].reshape(-1, 25, 3, 3)
    marg, risk, _, _ = projected(tempo)
    seq = order(risk)[:, :1]
    table, prior = match(marg, seq, cross)
    row = np.arange(len(ix))
    left, right = seq[:, 0] // 5, 5 + seq[:, 0] % 5

    def rates(p):
        return np.stack([p[:, 0, 3, :3].sum(1), p[:, 0, :3, 3].sum(1)], 1)

    call = rates(table)
    single = call.sum(1)
    v = collapse(table[:, 0])
    fraction = risk.max(1) / prior[:, 0, 3, 3].clip(1e-12)
    adjusted = move(v, np.minimum(v[:, 0], v[:, 3]) * fraction)[:, 1:3].sum(1)
    base = rates(prior)
    groups = []
    results = []
    for kind, cut in [("One", 0.6), ("One", 0.75), ("Adjusted", 0.75), ("Named", 0.45), ("Initial", 0.35)]:
        broad = kind in ("One", "Adjusted")
        rightside = (call[:, 1] > call[:, 0]) if kind != "Initial" else np.ones(len(ix), bool)
        who = np.where(rightside, right, left)
        other = np.where(rightside, left, right)
        top = single if broad else call[row, rightside.astype(int)]
        if kind == "Adjusted":
            top = adjusted
        naive = base.sum(1) if broad else base[row, rightside.astype(int)]
        sel = (risk.max(1) >= 0.02) & (top >= cut)
        if kind == "Initial":
            sel &= slots[row, right] == z["killer"][m]
        sel = np.flatnonzero(sel)
        calls = sel[np.unique(z["r"][ix[sel]], return_index=True)[1]]
        rows = []
        leads = []
        hits = third = both = neither = 0
        for i in calls[np.argsort(-top[calls])]:
            a = ix[i]
            rec = frame.iloc[i]
            killer = z["killer"][a]
            dst, peer = who[i], other[i]
            if broad:
                dst, peer = left[i], right[i]
            header = name(slots[i, dst])
            target = name(slots[i, peer])
            pick = (
                ("or " + target + " · Exactly one gun death") if broad else ("falls · " + target + " avoids gun death")
            )
            lost = dead[i, dst] < 999
            second = dead[i, peer] < 999
            hit = (lost != second) if broad else lost and not second
            both += int(lost and second)
            neither += int(not lost and not second)
            if hit:
                hits += 1
                r = dst if lost else peer
                k = peer if lost else dst
                leads.append(dead[i, r] / 64)
                source = death[i, 1, r % 5, k % 5] if r < 5 else death[i, 0, k % 5, r % 5]
                third += int(source != dead[i, r])
            friends = []
            story = []
            for r, j in enumerate(slots[i]):
                x = z["state"][a, j]
                if x[5] <= 0:
                    continue
                flags = [f"{int(x[5])} HP"]
                if j == killer:
                    flags.append("Initial killer")
                if x[14] > 0:
                    flags.append("Flash timer")
                hint = "No gun damage"
                if t[i, r] < 999:
                    names = " + ".join(
                        name(slots[i, k + 5 * (r < 5)]) for k in np.flatnonzero(actual["source"][i, r, :5] > 0)
                    )
                    hint = f"{names} at +{t[i, r] / 64:.3f} s"
                    if dead[i, r] < 999:
                        hint += f" · Gun death +{dead[i, r] / 64:.3f} s"
                    else:
                        hint += f" · Lost {int(hp[i, r])} gun HP"
                if dead[i, r] < 999:
                    gun = death[i, 1, r, :] if r < 5 else death[i, 0, :, r % 5]
                    src = gun.argmin() + 5 * (r < 5)
                    hint += " by " + name(slots[i, src])
                if r in (dst, peer):
                    story.append(f"{name(j)} · " + hint)
                friends.append(
                    [
                        name(j),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        hint,
                        pred["contact"][i, r],
                        pred["lost"][i, r],
                        pred["wound"][i, r],
                    ]
                )
            story.append(("T" if z["win"][a] == (killer < 5) else "CT") + " won")
            team = f"{name(killer)} killed {name(z['victim'][a])} {z['age'][a] / 64:.2f} s ago"
            side = "T" if killer < 5 else "CT"
            rate = f"{side} round estimate · {odds[i]:.1%} · Independent pair estimate for this call · {naive[i]:.1%}"
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][a]}",
                    a=header,
                    b=target,
                    pick=pick,
                    p=top[i],
                    lines=f"within {(96 - z['age'][a]) / 64:.2f} s",
                    friends=friends,
                    team=team,
                    odds=rate,
                    result=" · ".join(story),
                    ok=bool(hit),
                )
            )
        n = len(rows)
        assert 0 < hits < n
        avg = top[calls].mean()
        groups.append(dict(name=f"{kind} · ≥{cut:.0%}", rows=rows, hits=hits, avg=avg, metric=6))
        for ok in [True, False]:
            v = next(vv for vv in rows if vv["ok"] == ok)
            print(kind, v["meta"], v["a"], v["b"], round(v["p"], 3), v["team"], v["odds"], v["result"])
        results.append(
            dict(
                task=kind,
                cut=cut,
                n=n,
                rounds=len(np.unique(z["r"][m])),
                hits=hits,
                miss=n - hits,
                third_party=third,
                both=both,
                neither=neither,
                independent=naive[calls].mean(),
                expected=avg,
                rate=hits / n,
                lead_seconds=np.median(leads),
                early=(np.array(leads) >= 0.25).sum(),
            )
        )
    path = CACHE / "dueldesk_local" / "lepidocrocite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "lepidocrocitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
