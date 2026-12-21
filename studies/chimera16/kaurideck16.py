"""Kauri. Forecast the first exchange and how it resolves. Spectator only.

First qualifying pause per round for each independent list. The opening
exchange is opposing gun HP through the first casualty by three seconds,
or an opposing kill itself if earlier. Equal ticks allow HP. Ringed
players indicate the leading forecast for the opening exchange.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import events, first
from estuarygrid16 import read
from history16 import OUT, development
from irokobank16 import BANK
from irokodeck16 import page as shell
from kauribank16 import FILE
from kauriscore16 import truth
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Can a teammate trade?", "Who wins the first exchange?")
    s = s.replace(
        "Watch the most likely duel. Who else could take the next shot before the three seconds run out?",
        "Pick the first player to deal damage, then check who gets the first kill.",
    )
    s = (
        s[: s.index("<p>Every list takes")]
        + """
<p>The rings show the leading forecast for the first opposing gun damage or earlier opposing kill.
The other calls average over possible opening pairs. They can include a trade later in the window.
A change of direction means the injured player kills the original attacker first.
A different duel means one or both participants change. Lead is to the first exchange.
Each list takes its first qualifying pause per round. Compare finds a similar duel in a different series.</p>
"""
        + s[s.index("<script>") :]
    )
    return s


def main():
    d = development()[0]
    z = read()
    _, fall, killer, _ = events(d, z)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(OUT / "kauriscore-local.npz") as f:
        y = dict(f)
    np.testing.assert_array_equal(t["r"], y["r"])
    with np.load(FILE) as f:
        g = dict(f)
    observed_bank = truth(t, g)
    loc = np.arange(len(t["r"]))
    pairs = y["exchange"][:, :50].argmax(1)
    victims = pairs // 5
    killers = 5 * (1 - victims // 5) + pairs % 5

    def group(p):
        return [p["exchange"][loc, pairs], p["convert"], p["turn"], p["elsewhere"]]

    probs = group(y)
    observed = group(observed_bank)
    cases, answers, rows = [], [], []
    modes = [
        ("Name both players · 45%", 0.45),
        ("Same direction · 60%", 0.6),
        ("Reversed · 14%", 0.14),
        ("Different duel · 12%", 0.12),
    ]
    for m, (name, cut) in enumerate(modes):
        p = probs[m]
        good = observed[m] > 0
        ids = loc[p >= cut]
        take = ids[first(t["g"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        lag = g["lag"][hit]
        wait = t["delay"][hit]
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
                death_lead=float(np.median(wait) / 64) if m > 0 else None,
                death_one=int((wait >= 64).sum()) if m > 0 else None,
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
                f"{who} opens against {foe}",
                "The opener gets the first kill on that opponent",
                "The first target kills the opener first",
                "A different pairing gets the first kill",
            ][m]
            lag0 = t["lag"][b]
            out = []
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
                    hit=f"Likeliest opener · {who} over {foe} ({probs[0][b]:.1%})",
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
                    note=f"Same direction {y['convert'][b]:.1%}, reversed {y['turn'][b]:.1%}, "
                    f"different pair {y['elsewhere'][b]:.1%}, no attributed kill {y['pair'][b, 50]:.1%}.",
                )
            )
            if good[b] not in printed or (good[b] and g["lag"][b] >= 64 and "long" not in printed):
                printed.add(good[b])
                if good[b] and g["lag"][b] >= 64:
                    printed.add("long")
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "kaurideck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "kauri.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
