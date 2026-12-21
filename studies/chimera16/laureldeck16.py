"""Laurel. Spectator replay of firing clocks at active pauses.

First call per round in each list. Only clocks with recent gunfire
from a living player and no opposing gun HP in that second. Fire
means first shooter by eight ticks with no tie. Short damage is
opposing firearm HP by eight ticks through the first casualty. Long
exchange is the Kauri opening by three seconds after one second
without an exchange. The clock strip shows per-actor firing times,
then the reveal reports observed first shots to the same deadline.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import events, first
from estuarygrid16 import read
from history16 import OUT, development
from irokobank16 import BANK
from kauribank16 import FILE
from kaurideck16 import page as shell
from laurelbank16 import FILE as CUE
from laurelscore16 import truth
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Who wins the first exchange?", "Who fires next?")
    s = s.replace(
        "Pick the first player to deal damage, then check who gets the first kill.",
        "Read the last three shot times. Watch who fires in the next eight ticks and who actually deals damage.",
    )
    s = s.replace("FORECAST · WITHIN 3 S", "SPECTATOR FORECAST")
    s = s.replace(
        "The shot forecast covers three seconds from the pause.",
        "The player rows show the probability of firing in the next eight ticks.",
    )
    s = (
        s[: s.index("<p>The rings show")]
        + """
<p>Eight ticks last 125 ms. Under each live player, numbers mark past shot ticks relative to the pause.
Each bar gives that player’s chance of first firing on one of the next eight ticks.
The past shots and forecasts stay fixed as you scrub. The rings mark the leading opening pair over three seconds.
An opposing kill can open the exchange before gun damage.
Every list takes one first call per round at pauses with recent gunfire and no opposing firearm damage
in the last second. Compare selects a similar duel from another series.</p>
"""
        + s[s.index("<script>") :]
    )
    s = s.replace(
        "</style>",
        """
.bins{display:flex;gap:2px;height:17px;align-items:end;margin:3px 0}
.bins i{flex:1;min-width:3px;background:currentColor;opacity:.84}
</style>""",
    )
    s = s.replace(
        "lines.push('<div style=",
        """
   const past=c.ago[j].filter(t=>t<64).reverse().map(t=>t===0?'0':'−'+t).join(' ');
   const bars=c.bins[j].map((p,i)=>'<i title="+'+(i+1)+' · '+pct(p)+'" style="height:'+
      (1+16*p)+'px"></i>').join('');
   lines.push('<div style=""",
    )
    s = s.replace(
        "(cue||'—')+'</small></div>'",
        """(cue||'—')+' · Past '+(past||'—')+
        '</small><span class="bins">'+bars+'</span></div>'""",
    )
    s = s.replace(
        "g.median.toFixed(2)+' s. '+g.half+' hits had over half a second of warning.'",
        "g.median.toFixed(3)+' s to the target event.'",
    )
    return s


def main():
    d = development()[0]
    z = read()
    _, fall, killer, _ = events(d, z)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "laurelscore-local.npz") as f:
        y = dict(f)
    np.testing.assert_array_equal(t["r"], y["r"])
    with np.load(FILE) as f:
        g = dict(f)
    with np.load(CUE) as f:
        z0 = dict(f)
    observed_bank = truth(t, g, z0)
    loc = np.arange(len(t["r"]))
    pairs = y["exchange"][:, :50].argmax(1)
    victims = pairs // 5
    killers = 5 * (1 - victims // 5) + pairs % 5
    active = y["active"]
    shooter = y["order"][:, :10].argmax(1)

    def group(p):
        return [p["order"][loc, shooter], p["impact"], p["exchange"][loc, pairs], p["start"][:, 1:100:2].sum(1)]

    probs = group(y)
    observed = group(observed_bank)
    cases, answers, rows = [], [], []
    modes = [
        ("Next shooter · 60%", 0.60),
        ("Damage in 8 ticks · 15%", 0.15),
        ("Opening pair · 35%", 0.35),
        ("Late exchange · 25%", 0.25),
    ]
    for m, (name, cut) in enumerate(modes):
        p = probs[m]
        good = observed[m] > 0
        ids = active[p[active] >= cut]
        take = ids[first(t["g"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lag = t["when"][hit].min(1) if m == 0 else g["lag"][hit]
        wait = t["delay"][hit]
        confirmed = wait < 999
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(t["g"][active])),
                hits=len(lag),
                false=len(take) - len(lag),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lag) / 64),
                half=int((lag > 32).sum()),
                one=int((lag >= 64).sum()),
                deaths=int(confirmed.sum()),
                trades=int((t["wait"][hit] < 999).sum()),
            )
        )
        src = z["x"][take, -1, killers[take]]
        dst = z["x"][take, -1, victims[take]]
        design = np.c_[
            src[:, 5] / 50,
            dst[:, 5] / 50,
            np.linalg.norm(src[:, :3] - dst[:, :3], axis=1) / 700,
            t["live"][take].reshape(-1, 2, 5).sum(2),
            victims[take] // 5,
            src[:, 7] / 4000,
            dst[:, 7] / 4000,
        ]
        cost = cdist(design, design)
        series = d.series.to_numpy()[r]
        cost[series[:, None] == series] = np.inf
        neighbor = cost.argmin(1)
        assert (series != series[neighbor]).all()
        near = neighbor + len(cases)
        printed = set()
        for b, other in zip(take, near, strict=True):
            s = t["g"][b]
            entry = d.iloc[t["r"][b]]
            a, v = int(killers[b]), int(victims[b])
            who, foe = role(a), role(v)
            live = t["live"][b]
            assert live[a] and live[v]
            order = [k for k in range(10) if live[k] and k not in (a, v)] + [a, v]
            pose = z["x"][b, [0, 1, 3, 4, 5]].transpose(1, 0, 2)
            tags = np.zeros((10, 5, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            tags[:, -1, 1] = t["state"][b, :, :, 10].any(1)
            tags[:, -1, 2:] = t["heard"][b, :, ::-1].any(2)
            lead = role(shooter[b])
            call = [
                f"{lead} fires first within 8 ticks, without a tie",
                "Opening damage within 8 ticks",
                f"{who} opens against {foe} by three seconds",
                "Exchange after one second and by three",
            ][m]
            lag0 = t["lag"][b]
            times = t["when"][b]
            shots = [f"{role(i)} +{times[i]}" for i in np.argsort(times, kind="stable") if times[i] <= 8]
            out = ["First shots by tick 8 · " + (", ".join(shots) or "none")]
            e = g["first"][b]
            if e < 50 and g["hp"][b] > 0:
                target = e // 5
                source = 5 * (1 - target // 5) + e % 5
                out.append(f"+{g['lag'][b] / 64:.2f}s {role(source)} hits {role(target)} for {g['hp'][b]} HP")
            for q in np.argsort(lag0, kind="stable"):
                if lag0[q] == 999:
                    continue
                idx = killer[s, q]
                assert fall[s, q] == lag0[q] + t["clock"][b]
                text = f"{role(q)} falls"
                if idx >= 0 and idx != q:
                    text += f" to {role(idx)}"
                out.append(f"+{lag0[q] / 64:.2f}s {text}")
            if lag0.min() == 999:
                out.append("No casualty within the window")
            if t["wait"][b] != 999:
                out.append("Trader survives" if observed_bank["safe"][b] else "Trader dies in window")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[b]), text=" · ".join(out)))
            value = (
                f"T win {y['win'][b]:.1%} · Next three seconds, trade {y['trade'][b]:.1%}, "
                f"trade with trader surviving {y['safe'][b]:.1%}."
            )
            seconds = (t["clock"][b] - z["start"][b]) / 64
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[b]),
                    hit=f"First to fire · {lead} {probs[0][b]:.1%}",
                    call=call,
                    t=role(min(a, v)),
                    ct=role(max(a, v)),
                    names=[role(k) for k in range(10)],
                    src=a,
                    dst=v,
                    order=order,
                    wide=screen(pose, np.flatnonzero(live)),
                    close=screen(pose, [a, v]),
                    tags=tags.tolist(),
                    fire=(1 - y["timing"][b, :, 8]).tolist(),
                    value=value,
                    live=live.tolist(),
                    ago=z0["ages"][b].tolist(),
                    bins=y["timing"][b, :, :8].round(5).tolist(),
                    note=f"The cooldown model gives {lead} {y['timer'][b, shooter[b]]:.1%}. "
                    f"Opening pair · {who} against {foe} {probs[2][b]:.1%}. "
                    f"Damage in eight ticks {y['impact'][b]:.1%}.",
                )
            )
            if good[b] not in printed or (good[b] and g["lag"][b] >= 64 and "long" not in printed):
                printed.add(good[b])
                if good[b] and g["lag"][b] >= 64:
                    printed.add("long")
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "laureldeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "laurel.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
