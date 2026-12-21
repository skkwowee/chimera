"""Replay the first alert for a player outside the original duel.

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

OPTIONS = ["Delayed loss · 25%", "Trade · 30%", "Kill and live · 40%", "Kill and die · 10%"]


def template():
    root = Path(__file__).parent
    page = (root / "prismcall16.html").read_text()
    top = page[: page.index("<option")].replace("Who meets whom?", "Who else is exposed?")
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
The loss can occur after this forecast. Only players outside the initial duel qualify.
A delayed loss means death 0.5 to 2 seconds after the clock. The kill modes require at least one gun kill
within 2 seconds and the indicated survival status at 2 seconds.</p>
<p>Positions omit walls, floors and smoke. Step and shot counts cover the last half second.
Demo cues cannot confirm perception. The forecast resolves death timing, then a kill and a possible trade.
Target, threat, cover and cue show the strongest estimated link above a weight cutoff.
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
    win = load("fordvalue-strict")["press"]
    risk = load("fordpath-strict-chain")["player224"]
    assert np.all(risk[:, :, 3] <= risk[:, :, 0] + 1e-6)
    assert np.all(risk[:, :, 2] <= risk[:, :, 1] + 1e-6)
    np.testing.assert_allclose(risk[:, :, 1], risk[:, :, 4] + risk[:, :, 5], atol=1e-6)
    slot = np.arange(10)
    outside = z["live"] & (slot != z["i"][:, None]) & (slot != z["j"][:, None])
    edge = load("fordedge")["press"]
    kill = np.full_like(z["died"], 999)
    ii, jj = np.where((z["killer"] >= 0) & (z["died"] <= 128))
    np.minimum.at(kill, (ii, z["killer"][ii, jj]), z["died"][ii, jj])
    blind = flash(z)
    shots = z["emit"][:, 1]
    cards = []
    answers = []
    rows = []
    poses = z["x"][:, [0, 1, 2, 4, 5]][:, :, :, [0, 1, 2, 3, 5]]
    q = np.arange(len(r))
    for mode, cut in enumerate([0.25, 0.30, 0.40, 0.10]):
        p = np.where(outside, risk[:, :, [3, 2, 4, 5][mode]], -1)
        h = p.argmax(1)
        lag = [z["died"], trade["lag"], kill, kill][mode][q, h]
        dead = z["died"][q, h] <= 128
        actual = (lag <= 128) & [lag >= 32, lag > 0, ~dead, dead][mode]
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
                premature=((lag[sel] < 32) & (mode == 0)).sum(),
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
            question = (
                f"Will {who} "
                + [
                    "die between 0.5 and 2 seconds?",
                    "trade within 2 seconds?",
                    "get a gun kill and survive 2 seconds?",
                    "get a gun kill and die within 2 seconds?",
                ][mode]
            )
            stats = []
            for k in range(10):
                if not z["live"][i, k]:
                    stats.append(None)
                    continue
                death, frag = risk[i, k, :2]
                message = f"2s outlook · Survive {1 - death:.0%} · Gun kill {frag:.0%} "
                message += f"· Trade {risk[i, k, 2]:.0%} · Delayed loss {risk[i, k, 3]:.0%}"
                cue = f"Shots {shots[i, k, 0]} · Steps {shots[i, k, 1]}"
                cue += " · Flash possible" if blind[i, k] else ""
                for link, label in enumerate(["Target", "Threat", "Cover", "Cue"]):
                    w = edge[i, link, k]
                    if w.max() >= 0.12:
                        cue += f" · {label} {name(w.argmax())}"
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
            detail = []
            for j in np.flatnonzero(z["died"][i] <= 128):
                t = z["died"][i, j]
                k = z["killer"][i, j]
                action = f"{name(k)} killed {name(j)}" if k >= 0 else f"{name(j)} died"
                if z["trade"][i, j]:
                    action += " (trade)"
                detail.append((t, f"{action} +{t / 64:.2f}s"))
            outcome = " · ".join(text for _, text in sorted(detail)) or "No further losses"
            result = "Hit" if actual[i] else "Miss"
            life = "survived" if z["died"][i, h[i]] > 128 else "died"
            desc = f"{result} · {outcome} · {who} {life} · {'T' if f.win else 'CT'} won"
            answers.append(dict(ok=bool(actual[i]), desc=desc))
            if abs(prob[i] - 0.4) < 0.003 and lag[i] >= 64:
                print(cards[-1]["match"], cards[-1]["meta"], question, prob[i], stats[h[i]], win[i], desc)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "forddeck.csv", index=False)
    print(tab.to_string(index=False))
    out = OUT / "dueldesk_local"
    out.mkdir(exist_ok=True)
    payload = json.dumps([cards, answers], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "ford.html").write_text(template().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
