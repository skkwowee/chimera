"""Jarrah. Review the killer's follow-up. Offline spectator only.

Each list takes the first qualifying pause per round. Measure lead to
the first death. Follow five seconds from that event. For the damage
lists, a hit must name the first teammate to encounter the killer by
gun HP or a lethal gun event and get the direction right. The selected
helper and selected first kill are separate marginal predictions.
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
from jarrahrace16 import race
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Can a teammate trade?", "Can the killer get a second?")
    s = s.replace(
        "Who else could take the next shot before the three seconds run out?",
        "After the first death, follow the killer for another five seconds.",
    )
    s = s.replace("FORECAST · WITHIN 3 S", "FIRST KILL BY 3 S · THEN 5 S")
    s = s.replace("Reveal the next 3 s", "Reveal the sequence")
    s = (
        s[: s.index("<p>Every list takes")]
        + """
<p>Each list takes its first qualifying pause per round. Stop means the victim’s team gun-kills the killer
before that killer gets another gun kill against them. Repeat means the killer gets there first.
Only exchanges with the remaining teammates count. Other fights can intervene.
The first gun damage can involve a different player from the next kill. A lethal gun event also counts as damage.
The rings mark the most likely first kill. Both the helper and the outcome predictions
average over possible first kills. Compare uses similar duels from a different series.
Lead is to the first death.</p>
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
    with np.load(OUT / "irokoscore-local.npz") as f:
        y = dict(f)
    np.testing.assert_array_equal(t["r"], y["r"])
    f = race(t)
    with np.load(OUT / "jarrahscore-local.npz") as archive:
        j = dict(archive)
    np.testing.assert_array_equal(t["r"], j["r"])
    loc = np.arange(len(t["r"]))
    pairs = y["pair"][:, :50].argmax(1)
    victims = pairs // 5
    killers = 5 * (1 - victims // 5) + pairs % 5
    helper = j["partner"][:, :20].reshape(-1, 10, 2).argmax(1)
    probs = [j["stop"], j["repeat"], j["partner"][loc, 2 * helper[:, 0]], j["partner"][loc, 2 * helper[:, 1] + 1]]
    actual = np.where(f[:, 0] == 10, 20, 10 * (t["start"] // 10) + f[:, 0])
    observed = [f[:, 1] == 1, f[:, 1] == 2, actual == 2 * helper[:, 0], actual == 2 * helper[:, 1] + 1]
    cases, answers, rows = [], [], []
    modes = [
        ("Stop · 20%", 0.20),
        ("Repeat · 15%", 0.15),
        ("Teammate deals first · 12%", 0.12),
        ("Teammate takes first · 10%", 0.10),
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
        wait = f[hit, 3 if m < 2 else 2]
        assert (wait < 999).all()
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
                resolution_lead=float(np.median(wait) / 64),
                resolution_one=int((wait >= 64).sum()),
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
                "A teammate stops the killer",
                "The killer gets a second kill first",
                f"{role(helper[b, 0])} deals the first follow-up damage",
                f"{role(helper[b, 1])} takes the first follow-up damage",
            ][m]
            stop = 192 if t["delay"][b] == 999 else t["delay"][b] + 320
            dt = fall[s] - t["clock"][b]
            lag0 = np.where((dt > 0) & (dt <= stop), dt, 999)
            out = []
            if actual[b] != 20:
                helper_name = role(actual[b] // 2)
                verb = "takes" if actual[b] % 2 else "deals"
                out.append((f[b, 2], f"{helper_name} {verb} first follow-up damage"))
            for q in np.argsort(lag0, kind="stable"):
                if lag0[q] == 999:
                    continue
                idx = killer[s, q]
                text = f"{role(q)} falls"
                if idx >= 0 and idx != q:
                    text += f" to {role(idx)}"
                out.append((lag0[q], text))
            out = [f"+{t0 / 64:.2f}s {desc}" for t0, desc in sorted(out, key=lambda x: x[0])]
            if not out:
                out.append("No death by three seconds")
            else:
                out.append(["Neither follow-up kill", "Killer stopped", "Killer repeats"][f[b, 1]])
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[b]), text=" · ".join(out)))
            value = (
                f"T win {j['win'][b]:.1%} · Roster {j['roster'][b]:.1%}. "
                f"Both kills by 3 s with a surviving trader {j['safe'][b]:.1%}."
            )
            seconds = (t["clock"][b] - z["start"][b]) / 64
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[b]),
                    hit=f"Likeliest first kill · {who} over {foe} ({y['pair'][b, pairs[b]]:.1%})",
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
                    note=f"First death by three seconds {y['death'][b]:.1%}. Including its five-second follow-up, "
                    f"stop {j['stop'][b]:.1%}, repeat {j['repeat'][b]:.1%}.",
                )
            )
            if good[b] not in printed or (good[b] and lag0.min() >= 64 and "long" not in printed):
                printed.add(good[b])
                if good[b] and lag0.min() >= 64:
                    printed.add("long")
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "jarrahdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "jarrah.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
