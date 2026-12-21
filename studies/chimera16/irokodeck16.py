"""Iroko · which teammate might trade? Offline, spectator only.

The first pause per round meeting each threshold. A nomination refers
to the marginal most likely pair or trader, selected before scoring.
Lead measured to the first death, even for a trade. Median trade lead
and count at least one second before the return kill shown separately.
For context, rings mark the most likely directed pair in all modes.
These are marginal forecasts and need not belong to a single sequence.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import page as shell
from balsadeck16 import screen
from cedarview16 import events, first
from estuarygrid16 import read
from history16 import OUT, development
from irokobank16 import BANK
from irokoscore16 import actual
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Who gets the next kill?", "Can a teammate trade?")
    s = s.replace(
        "Pause one eighth of a second after a hit, with all ten alive. Follow the rings around the original duel.",
        "Watch the most likely duel. Who else could take the next shot before the three seconds run out?",
    )
    s = s.replace("−0.625 s", "−1 s").replace("NEXT KILL · WITHIN 2 S", "FORECAST · WITHIN 3 S")
    s = s.replace("Dots join the initial pair", "Rings mark the forecast pair")
    s = s.replace("FIRST 5v5 PER ROUND", "FIRST CALL PER ROUND")
    s = s.replace("Reveal the next 2 s", "Reveal the next 3 s").replace(
        "Compare similar injury", "Compare similar duel"
    )
    s = (
        s[: s.index("<p>For spectator replay")]
        + """
<p>For spectator replay only. These diagrams show both sides, omit walls and height,
and follow only players still alive at the pause. The shot forecast covers three seconds from the pause.
At the pause, Eye indicates possible sight of an opponent after approximate smoke and flash checks.
Gun and Step indicate nearby sounds in the last second in quarter-second bins without a nearby friendly source.
These estimates cannot establish sight or hearing.</p>
<p>Every list takes its first qualifying pause per round. A trade requires another teammate
to shoot and kill the first killer before the window ends and survive that tick.
Lead is measured to the initial death. The most likely duel and most likely trader
are separate predictions. Compare finds a different series with similar health,
gear, distance and numbers alive.</p>
"""
        + s[s.index("<script>") :]
    )
    s = s.replace("'−0.375 s','−0.250 s','Hit'", "'−0.5 s','−0.25 s','−0.125 s'")
    s = s.replace(
        "const cue=",
        """if(!c.live[j]){lines.push('<div>'+c.names[j]+' · Out at pause</div>');continue;}
   const cue=""",
    )
    s = s.replace("All ten players ·", "Alive at pause ·")
    return s


def main():
    d = development()[0]
    z = read()
    _, fall, killer, _ = events(d, z)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "irokoscore-local.npz") as f:
        y = dict(f)
    np.testing.assert_array_equal(t["r"], y["r"])
    truth = actual(t)
    loc = np.arange(len(t["r"]))
    pairs = y["pair"][:, :50].argmax(1)
    victims = pairs // 5
    killers = 5 * (1 - victims // 5) + pairs % 5
    trader = y["credit"][:, :10].argmax(1)

    def group(p):
        return [p["trade"], p["credit"][loc, trader], p["pair"][loc, pairs], p["late"]]

    probs = group(y)
    observed = group(truth)
    cases, answers, rows = [], [], []
    modes = [
        ("Any trade · 10%", 0.10),
        ("Named trader · 6%", 0.06),
        ("Named kill · 40%", 0.40),
        ("First death after 1 s · 35%", 0.35),
    ]
    for m, (name, cut) in enumerate(modes):
        p = probs[m]
        good = observed[m] > 0
        ids = loc[p >= cut]
        take = ids[first(t["g"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lag = t["delay"][hit]
        wait = t["wait"][hit]
        stats = bootstrap(d, r)(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(t["g"])),
                hits=len(lag),
                false=len(take) - len(lag),
                mean=float(p[take].mean()),
                rate=float(good[take].mean()),
                low=float(stats["low"]),
                high=float(stats["high"]),
                median=float(np.median(lag) / 64),
                half=int((lag > 32).sum()),
                one=int((lag >= 64).sum()),
                return_lead=float(np.median(wait) / 64) if m < 2 else None,
                return_one=int((wait >= 64).sum()) if m < 2 else None,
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
            call = [
                "A teammate trades the first death",
                f"{role(trader[b])} makes the trade",
                f"{who} kills {foe} first",
                "No death for one second, then a death by three seconds",
            ][m]
            lag0 = t["lag"][b]
            out = []
            for q in np.argsort(lag0, kind="stable"):
                if lag0[q] == 999:
                    continue
                idx = killer[s, q]
                assert fall[s, q] == lag0[q] + t["clock"][b]
                text = f"{role(q)} falls"
                if idx >= 0 and idx != q:
                    text += f" to {role(idx)}"
                out.append(f"+{lag0[q] / 64:.2f}s {text}")
            if not out:
                out.append("No casualty within the window")
            if t["wait"][b] != 999:
                out.append("Trader survives" if truth["safe"][b] else "Trader dies in window")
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
                    hit=f"Likeliest first kill · {who} over {foe} ({probs[2][b]:.1%})",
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
                    fire=y["slot_fire"][b].tolist(),
                    value=value,
                    live=live.tolist(),
                    note=f"First death within one second {y['early'][b]:.1%}, later in the window {y['late'][b]:.1%}, "
                    f"no death {y['start'][b, -1]:.1%}.",
                )
            )
            if good[b] not in printed or (good[b] and lag0.min() >= 64 and "long" not in printed):
                printed.add(good[b])
                if good[b] and lag0.min() >= 64:
                    printed.add("long")
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "irokodeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "iroko.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
