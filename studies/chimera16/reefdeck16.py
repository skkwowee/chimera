"""Two-second spectator review at half a second after firearm injury.

Use reefhelp first alerts, and the same rule with no currently aligned
guard. The five scrubbable samples end at the forecast, including turns
and health changes. No answer is used in card selection or ordering.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import bounds, first
from refugegrid16 import read


def name(j):
    return ("T" if j < 5 else "CT") + str(1 + j % 5)


def original(z):
    for cut, all_cases in [(0.4, True), (0.2, True), (0.2, False)]:
        yield z["forward"], cut, (all_cases | ~z["aligned"].any(1)), 0, dict(aligned_allowed=all_cases)


def build(
    *,
    study="reef",
    policies=original,
    labels=("40% alert", "20% alert", "20% · no green ring"),
    title="Covering the shooter",
    impact=False,
):
    d = development()[0]
    with np.load(OUT / f"{study}help-local.npz") as f:
        z = dict(f)
    v = read()
    key = pd.MultiIndex.from_arrays([v[q] for q in ["r", "tick", "i", "j"]])
    ids = key.get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"] - (0 if impact else 32), z["i"], z["j"]]))
    assert (ids >= 0).all()
    offsets = [-32, -16, -8, -1, 0] if impact else [0, 8, 16, 24, 32]
    at = [list(v["off"]).index(k) for k in offsets]
    x = v["x"][ids][:, at, :][:, :, :, [0, 1, 2, 3, 5]]
    cards = []
    answers = []
    rows = []
    for mode, (p, cut, mask, minimum, details) in enumerate(policies(z)):
        take = (p >= cut) & mask
        sel = first(take, z["r"], z["tick"])
        target = z["counter"] & (z["interception"] >= minimum)
        hit = target[sel]
        if impact:
            tied = z["guard"] & (z["hit"] == z["interception"][:, None])
            identity = np.where(tied.sum(1) == 1, tied.argmax(1), -1)
            named = hit & (z["named"][sel] == identity[sel])
            nearest = hit & (z["nearest"][sel] == identity[sel])
            a, b = bounds(named.astype(float) - nearest, d.series.to_numpy()[z["r"][sel]])
            details.update(
                minimum_ticks=minimum,
                too_soon=(z["counter"][sel] & ~hit).sum(),
                named=named.sum(),
                nearest=nearest.sum(),
                gap_lo=a,
                gap_hi=b,
            )
        lead = z["interception"][sel][hit]
        lo, hi = bounds(hit, d.series.to_numpy()[z["r"][sel]])
        rows.append(
            dict(
                task="alert",
                cut=cut,
                **details,
                eligible=len(np.unique(z["r"])),
                n=len(sel),
                hits=hit.sum(),
                false=(~hit).sum(),
                forecast=p[sel].mean(),
                actual=hit.mean(),
                lo=lo,
                hi=hi,
                half=(lead >= 32).sum(),
                early=(lead >= 64).sum(),
                median=np.median(lead) / 64,
                trades=z["trade"][sel].sum(),
                helper_lost=z["drop"][sel].sum(),
            )
        )
        for i in sel[np.argsort(-p[sel], kind="stable")]:
            f = d.iloc[z["r"][i]]
            sec = (z["tick"][i] - z["start"][i]) / 64
            a, b, h = [int(z[k][i]) for k in ["i", "j", "chosen"]]
            xy = x[i][x[i, :, :, 4] > 0, :2].astype(float)
            center = (xy.max(0) + xy.min(0)) / 2
            zoom = (np.array([450, 260]) / np.ptp(xy, axis=0).clip(min=250)).min()
            frames = [
                [np.rint(player).astype(int).tolist() if player[4] > 0 else None for player in frame] for frame in x[i]
            ]
            assert frames[-1][h] and frames[-1][a]
            card = dict(
                mode=mode,
                match=" vs ".join(q.upper() for q in f.pair.split("|")),
                meta=f"{f['map'].title()} · Round {f['round']} · Forecast at {sec:.2f}s after freeze",
                prob=float(p[i]),
                a=a,
                v=b,
                h=h,
                box=[*center, zoom],
                frames=frames,
                guard=np.flatnonzero(z["aligned"][i]).tolist(),
            )
            if impact:
                card.update(minimum=minimum / 64, named=int(z["named"][i]))
            cards.append(card)
            ok = bool(target[i])
            if z["counter"][i]:
                flag = "Hit" if ok else "Too early"
                delay = z["interception"][i]
                who = np.flatnonzero(z["guard"][i] & (z["hit"][i] == delay))
                desc = f"{flag} · {', '.join(map(name, who))} damaged {name(h)} after {delay / 64:.2f}s"
            elif z["attack"][i] <= 128:
                desc = f"Miss · {name(h)} hit {name(a)} after {z['attack'][i] / 64:.2f}s"
            elif z["ta"][i] <= 128:
                desc = f"Miss · {name(a)} died after {z['ta'][i] / 64:.2f}s"
            else:
                desc = "Miss · No qualifying hit"
            if z["trade"][i]:
                desc += f" · {name(h)} traded for {name(b)}"
            if z["drop"][i]:
                desc += f" · {name(z['kill'][i])} killed {name(h)}"
            desc += " · " + ("T" if f.win else "CT") + " won"
            answers.append(dict(ok=ok, desc=desc))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / f"{study}deck.csv", index=False)
    print(frame.to_string(index=False))
    for hit in [True, False]:
        i = min(
            (i for i, c in enumerate(cards) if c["mode"] == 0 and answers[i]["ok"] == hit),
            key=lambda i: abs(cards[i]["prob"] - 0.63),
        )
        print({k: v for k, v in cards[i].items() if k != "frames"}, answers[i])
    page = Path(__file__).with_name("prismcall16.html").read_text()
    head = page[: page.index("<option")].replace("Who meets whom?", title)
    nav = "".join(f'<option value="{i}">{label}</option>' for i, label in enumerate(labels))
    nav += page[page.index("</select>") : page.index('<h2 id="question"')]
    body = Path(__file__).with_suffix(".html").read_text()
    if impact:
        swaps = [
            ("Time since injury", "Time from injury"),
            ("'+'+(f/8)", f"({offsets}[f]/64)"),
            ("the half-second mark", "the injury tick"),
            ("Green rings at +0.5s", "Green rings at impact"),
            (
                "'Two-second forecast · '",
                "(c.minimum?'First qualifying hit from '+c.minimum+' to 2s':'Any qualifying hit within 2s')+' · '",
            ),
            ("' is a possible helper.'", "' is a possible helper. Watch '+nameOf(c.named)+' for covering fire.'"),
            (
                "Replay signals cannot confirm perception.",
                "Projected openings use recent movement where no current line is estimated. "
                "The suggested player is chosen by aim, distance and readiness. "
                "The probability covers any teammate of the shooter. "
                "Earlier hits count as misses for delayed calls. "
                "Replay signals cannot confirm perception.",
            ),
        ]
        for before, after in swaps:
            assert body.count(before) == 1
            body = body.replace(before, after)
    content = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / f"{study}.html").write_text(head + nav + body.replace("__DATA__", content))


if __name__ == "__main__":
    build()
