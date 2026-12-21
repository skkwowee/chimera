"""Nyssa. Follow two casualties in order. Spectator-only replay.

One first alert per round on each list. Nominate players before
looking at later outcomes. Double exposure means two opponents have
a possible sightline now. Second means the first player dies by three
seconds and another dies by five. Use stable slot order for simultaneous
deaths. For the ordered forecast, report both warning times. The
current carrier can die after a handoff. No plant through fifteen
does not imply the bomb is never planted.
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
from merantibank16 import FILE as MERANTI
from merantiscore16 import actual
from nyssabank16 import FILE as NYSSA
from rotateroute16 import bootstrap
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Can a teammate trade?", "Who goes down next?")
    s = s.replace(
        "Watch the most likely duel. Who else could take the next shot before the three seconds run out?",
        "Follow the opening duel. Pick the second casualty and check whether the carrier survives.",
    )
    s = s.replace("FORECAST · WITHIN 3 S", "FORECAST AT PAUSE").replace("Reveal the next 3 s", "Reveal the outcome")
    s = s.replace("c.names[j]+' · '+unit", "c.names[j]+(c.holder===j?' · C4':'')+' · '+unit")
    s = s.replace("' shot<br><small>'", "' shot · '+pct(c.die[j])+' death<br><small>'")
    s = s.replace(
        "pct(c.die[j])+' death<br><small>'",
        """pct(c.die[j])+' death<br><small>'+pct(c.second[j])+' second · '+
        (f===4?c.watch[j]+' possible sightlines in · ':'')""",
    )
    s = (
        s[: s.index("<p>Every list takes")]
        + """
<p>The rings mark Kauri’s most likely opening exchange. The player rows estimate a shot within
three seconds, a death within five and the chance of being the second casualty.
Incoming sightlines count opponents with possible sight of that player at the pause.
Second requires one death by three seconds and another by five. The ordered list names
both casualties. Same-tick deaths use slot order. Lead is to the named event or to the
second casualty when both are named. Carrier calls refer to the holder at the pause,
even if the C4 changes hands. Plant and carrier forecasts come from a separate model.</p>
<p>Each list includes the first qualifying pause per round. Compare shows a similar opening
duel in another series. These calls use spectator information and cannot guide live play.</p>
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
        k0 = dict(f)
    np.testing.assert_array_equal(t["r"], k0["r"])
    with np.load(FILE) as f:
        g = dict(f)
    with np.load(MERANTI) as f:
        a0 = dict(f)
    with np.load(OUT / "nyssascore-local.npz") as f:
        y = dict(f)
    with np.load(OUT / "nyssavalue-strict-local.npz") as f:
        h = dict(f)
    with np.load(OUT / "oakgrid-local.npz") as f:
        holder = f["carrier"]
    with np.load(NYSSA) as f:
        cl = dict(f)
    for tab in (a0, y, h, g, cl):
        np.testing.assert_array_equal(tab["r"], t["r"])
    observed_bank = actual(t, a0)
    loc = np.arange(len(t["r"]))
    pairs = k0["exchange"][:, :50].argmax(1)
    victims = pairs // 5
    killers = 5 * (1 - victims // 5) + pairs % 5
    watch = t["state"][..., 9].sum(2).astype(int)
    np.testing.assert_array_equal(watch >= 2, cl["danger"])
    pick = y["slot_die"].argmax(1)
    exposed = (y["slot_die"] * cl["danger"]).argmax(1)
    next_one = y["second"][:, :10].argmax(1)
    joint = y["joint"][:, :, :10].reshape(len(loc), 100)
    order_id = joint.argmax(1)
    before, after = order_id // 10, order_id % 10
    dead = a0["lag"] < 999
    probs = [
        y["slot_die"][loc, pick],
        (y["slot_die"] * cl["danger"]).max(1),
        y["second"][loc, next_one],
        joint.max(1),
        h["stall"],
        h["plant15"],
    ]
    observed = [
        dead[loc, pick],
        dead[loc, exposed],
        cl["second"] == next_one,
        (before == t["start"] // 2) & (after == cl["second"]),
        h["stopped"],
        h["delay"] <= 15,
    ]
    lead = [a0["lag"][loc, pick], a0["lag"][loc, exposed], cl["delay"], cl["delay"], h["lag"], h["delay"] * 64]
    cases, answers, rows = [], [], []
    modes = [
        ("At risk · 60%", 0.6),
        ("Two sightlines · 50%", 0.5),
        ("Second casualty · 15%", 0.15),
        ("Both in order · 15%", 0.15),
        ("Carrier lost, no plant · 20%", 0.2),
        ("Plant by 15 s · 50%", 0.5),
    ]
    for m, (name, cut) in enumerate(modes):
        p = probs[m]
        good = observed[m] > 0
        ids = loc[p >= cut]
        take = ids[first(t["g"][ids], t["clock"][ids], p[ids])]
        take = take[np.argsort(-p[take], kind="stable")]
        r = t["r"][take]
        hit = take[good[take]]
        if m >= 4:
            np.testing.assert_array_equal(np.sort(take), loc[h["warn" if m == 4 else "call"]])
        lag = lead[m][hit]
        assert ((lag > 0) & (lag <= 960)).all()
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
                five=int((lag >= 320).sum()),
                lead_first=float(np.median(a0["first"][hit]) / 64) if m in (2, 3) else None,
                one_first=int((a0["first"][hit] >= 64).sum()) if m in (2, 3) else None,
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
            chosen = [pick[b], exposed[b], next_one[b], after[b], h["holder"][b], pick[b]][m]
            assert live[chosen]
            name0 = role(chosen)
            call = [
                f"{name0} falls within five seconds",
                f"{name0} faces multiple possible sightlines and falls by five seconds",
                f"{name0} is the second casualty",
                f"{role(before[b])} falls first and {name0} second",
                f"{name0} falls by five seconds and no plant by fifteen",
                "The bomb is planted within fifteen seconds",
            ][m]
            if m == 1:
                assert watch[b, chosen] >= 2
            if m == 4:
                assert holder[b, chosen]
            lag0 = a0["lag"][b]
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
                out.append("No casualty within five seconds")
            if t["wait"][b] != 999:
                out.append(
                    "Trader alive at three seconds" if observed_bank["safe"][b] else "Trader dies by three seconds"
                )
            dead = (lag0 < 999).reshape(2, 5).sum(1)
            out.append(f"Five-second losses T {dead[0]}, CT {dead[1]}")
            if np.isfinite(h["delay"][b]):
                out.append(f"Plant at +{h['delay'][b]:.2f}s")
            else:
                out.append("No plant this round")
            out.append("T won the round" if entry.win else "CT won the round")
            answers.append(dict(ok=bool(good[b]), text=" · ".join(out)))
            focus = role(next_one[b])
            value = (
                f"Second casualty · {focus} {y['second'][b, next_one[b]]:.1%}. "
                f"Any qualifying second casualty {y['double'][b]:.1%}. "
                f"Trade by three seconds {y['trade'][b]:.1%}, "
                f"with trader surviving {y['safe'][b]:.1%}. T win {y['win'][b]:.1%}."
            )
            seconds = (t["clock"][b] - z["start"][b]) / 64
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    p=float(p[b]),
                    hit=f"Opening pair · {who} over {foe} ({k0['exchange'][b, pairs[b]]:.1%})",
                    call=call,
                    holder=int(holder[b].argmax()) if holder[b].any() else -1,
                    die=y["slot_die"][b].tolist(),
                    second=y["second"][b, :10].tolist(),
                    watch=watch[b].tolist(),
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
                    note=f"5 s · T gain {y['t'][b]:.1%}, CT gain {y['ct'][b]:.1%}. 15 s · Plant {h['plant15'][b]:.1%}.",
                )
            )
            if good[b] not in printed or (good[b] and lead[m][b] >= 64 and "long" not in printed):
                printed.add(good[b])
                if good[b] and lead[m][b] >= 64:
                    printed.add("long")
                print(m, b, cases[-1]["match"], cases[-1]["meta"], call, p[b], value, answers[-1]["text"])
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "nyssadeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "nyssa.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
