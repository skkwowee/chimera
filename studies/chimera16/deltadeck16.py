"""Replay the first named trade or projected hit alert in each round.

Offline development spectator view. Current labels, ten-player status
and model scores are fixed at impact. Only the outcome reveal uses the
future. Cards are ordered by score and shared cases can recur by mode.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from deltagrid16 import read
from history16 import OUT, development
from leanwarn16 import bounds, first
from reefdeck16 import name
from reefhelp16 import flash

OPTIONS = ["Trade · 50%", "Trade · 30%", "Trade after 0.5s · 15%", "Opening pair · 15%"]


def template():
    root = Path(__file__).parent
    page = (root / "prismcall16.html").read_text()
    top = page[: page.index("<option")].replace("Who meets whom?", "Who will trade?")
    nav = "".join(f'<option value="{k}">{title}</option>' for k, title in enumerate(OPTIONS))
    nav += page[page.index("</select>") : page.index('<h2 id="question"')]
    body = (root / "reefdeck16.html").read_text()
    pane = body[: body.index('<p id="guard">')]
    pane = pane.replace("Time since injury", "Time from impact")
    pane += """
<p id="guard"></p><p id="clue"></p>
</article></div>
<footer><button id="reveal">Reveal next two seconds</button><div id="result" aria-live="polite"></div></footer>
<p>Offline spectator review. Every estimate uses both teams at impact, even when you scrub back.
Green rings mark opponents of the selected player who killed a teammate by gun in the last two seconds.
A trade requires shooting a teammate’s killer within two seconds of the loss.
The loss can occur after this forecast. Early trades count as misses in delayed mode.</p>
<p>Opening pair predicts the first unique gun hit between a teammate of the injured player and the shooting side,
through the shooter’s death or two seconds. A static probe suggests the selected angle could open.
Positions omit walls, floors and smoke. Step and shot counts cover the last half second.
Demo cues cannot confirm perception. Probability estimates are separate fits and can disagree.
Lists take the first alert per round and can overlap.</p>
</main>
"""
    draw = body[body.index("<script>") : body.index(" const p=slots[pick]")]
    draw = draw.replace("'+'+(f/8)", "([-64,-32,-16,-8,0][f]/64)")
    draw += """
 const p=slots[pick],who=nameOf(pick),t=c.stats[pick];
 el('step').textContent=who+(p?' · '+p[4]+' HP · Height '+p[2]+' · Yaw '+p[3]+'°':' · Out');
 el('guard').textContent=t?t[0]:'Out at impact';
 el('clue').textContent=t?t[1]:'';
"""
    draw += body[body.index(" const ring=") : body.index(" el('detail').textContent")].replace(
        "c.guard.includes(j)", "c.recent.includes(j)&&Math.floor(j/5)!==Math.floor(pick/5)"
    )
    draw += """
 el('detail').textContent=nameOf(c.a)+' injured '+nameOf(c.v)+'. Select any player to inspect their outlook.';
 el('question').textContent=c.question;
 el('readout').textContent='Forecast · '+(100*c.prob).toFixed(1)+'%   /   T round win · '+(100*c.win).toFixed(1)+'%';
"""
    return top + nav + pane + draw + body[body.index(" draw();\n}") :]


def main():
    d = development()[0]
    z = read()
    r = z["r"]

    def load(study):
        with np.load(OUT / f"{study}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_array_equal(z["tick"], f["tick"])
            return dict(f)

    trade = load("deltatrade")
    race = load("deltahelp")
    win = load("deltavalue-strict")["direct"]
    risk = load("deltarisk-strict")["cover"]
    blind = flash(z)
    shots = z["emit"][:, 1]
    cards = []
    answers = []
    rows = []
    poses = z["x"][:, [0, 1, 2, 4, 5]][:, :, :, [0, 1, 2, 3, 5]]
    q = np.arange(len(r))
    for mode, cut in enumerate([0.5, 0.3, 0.15, 0.15]):
        pair = mode == 3
        if pair:
            p = (race["edge"] * race["opening"]).reshape(len(r), 100)
            h, j = divmod(p.argmax(1), 10)
            actual = (race["attacker"] == h) & (race["victim"] == j)
            lag = race["lag"]
        else:
            p = trade["current"][:, :, 3 if mode == 2 else 0]
            h = p.argmax(1)
            lag = trade["lag"][q, h]
            actual = (lag <= 128) & (lag >= (32 if mode == 2 else 1))
        prob = p.max(1)
        sel = first(prob >= cut, r, z["tick"])
        hit = actual[sel]
        lo, hi = bounds(hit, d.series.to_numpy()[r[sel]])
        lead = lag[sel][hit]
        lives = z["died"][sel, h[sel]] > 128
        won = d.win.to_numpy()[r[sel]] == (h[sel] < 5)
        rows.append(
            dict(
                task="alert",
                mode=OPTIONS[mode],
                eligible=len(np.unique(r)),
                n=len(sel),
                hits=hit.sum(),
                false=(~hit).sum(),
                forecast=prob[sel].mean(),
                rate=hit.mean(),
                lo=lo,
                hi=hi,
                half=(lead >= 32).sum(),
                early=(lead >= 64).sum(),
                median=np.median(lead) / 64,
                survive_hit=lives[hit].mean(),
                survive_miss=lives[~hit].mean(),
                win_hit=won[hit].mean(),
                win_miss=won[~hit].mean(),
            )
        )
        for i in sel[np.argsort(-prob[sel], kind="stable")]:
            f = d.iloc[r[i]]
            sec = (z["tick"][i] - z["start"][i]) / 64
            x = poses[i]
            xy = x[x[:, :, 4] > 0, :2].astype(float)
            center = (xy.max(0) + xy.min(0)) / 2
            zoom = (np.array([450, 260]) / np.ptp(xy, axis=0).clip(min=250)).min()
            frames = [
                [np.rint(player).astype(int).tolist() if player[4] > 0 else None for player in frame] for frame in x
            ]
            who = name(h[i])
            if pair:
                question = f"Will {who} hit {name(j[i])} first across the supporting players’ fights?"
            else:
                window = "from 0.5 to 2s" if mode == 2 else "within 2s"
                question = f"Will {who} record a first return kill {window}?"
            stats = []
            for k in range(10):
                if not z["live"][i, k]:
                    stats.append(None)
                    continue
                death, frag = risk[i, k, :2]
                message = f"2s outlook · Survive {1 - death:.0%} · Gun kill {frag:.0%} "
                message += f"· Trade {trade['current'][i, k, 0]:.0%}"
                cue = f"Shots {shots[i, k, 0]} · Steps {shots[i, k, 1]}"
                cue += " · Flash possible" if blind[i, k] else ""
                stats.append([message, cue])
            assert stats[h[i]]
            cards.append(
                dict(
                    mode=mode,
                    prob=float(prob[i]),
                    win=float(win[i]),
                    a=int(z["i"][i]),
                    v=int(z["j"][i]),
                    h=int(h[i]),
                    meta=f"{f['map'].title()} · Round {f['round']} · {sec:.2f}s after freeze",
                    match=" vs ".join(s.upper() for s in f.pair.split("|")),
                    question=question,
                    box=[*center, zoom],
                    frames=frames,
                    stats=stats,
                    recent=np.flatnonzero(z["live"][i] & (trade["age"][i] < 128)).tolist(),
                )
            )
            if pair:
                a, b = race["attacker"][i], race["victim"][i]
                outcome = f"{name(a)} hit {name(b)} after {lag[i] / 64:.2f}s" if a >= 0 else "No unique first hit"
            elif lag[i] <= 128:
                outcome = f"{who} traded on {name(trade['foe'][i, h[i]])} after {lag[i] / 64:.2f}s"
            else:
                outcome = f"No trade by {who}"
            result = "Hit" if actual[i] else "Miss"
            life = "survived" if z["died"][i, h[i]] > 128 else "died"
            desc = f"{result} · {outcome} · {who} {life} · {'T' if f.win else 'CT'} won"
            answers.append(dict(ok=bool(actual[i]), desc=desc))
            if mode == 0 and abs(prob[i] - 0.6) < 0.003:
                print(cards[-1]["match"], cards[-1]["meta"], question, prob[i], desc)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "deltadeck.csv", index=False)
    print(tab.to_string(index=False))
    out = OUT / "dueldesk_local"
    out.mkdir(exist_ok=True)
    payload = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "delta.html").write_text(template().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
