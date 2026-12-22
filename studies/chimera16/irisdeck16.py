"""Iris. Freeze the most likely damage pair and review both fates.
No contact is required. A third player's line and first subsequent
damage are reported separately. Both rosters visible for replay only.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from gapfresh16 import rotate
from heatherscore16 import OUT, STATES, bootstrap, development, load, truth
from irispair16 import distribution, pick, support
from irisscore16 import read
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who survives the likely fight?")
    s = s.replace(" involved · ", " fall · ").replace("+' die'", "+' secure'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Track both teams from this gun kill to two seconds later or the round ending.
Gold marks the killer when outside the ringed pair. All roster probabilities freeze at the pause.</p>
<p>Gentian selects the two opponents most likely to name each other in a first damage exchange.
Cross estimates their survival. Compare Product, which treats the same risks as independent.
Either means exactly one named opponent falls. Split calls which one. Both requires both deaths.
Third uses Split when a teammate has an estimated view to one member of the pair.
These players can die elsewhere. No direct duel or trade is required.
Lead is to the first required death. Secure means a kill and survival. T win uses Access.</p>
<p>The note lists other live teammates with a possible line to one of the two opponents.
Reveal checks whether each such teammate's first opposing gun damage exchange
after the pause was a unique hit dealt to that particular target. This check is separate from the main call.</p>
<p>Eye is estimated after smoke and flash checks.
Gun and Step are nearby demo events without another friendly source in range in the same bin.
Fired marks own gunfire. The final two history bins each cover 125 ms.
The review connects recorded poses at 125 ms intervals. Paths omit walls and height.
A cross marks the last live sample. Cues cannot establish what a player perceived or why they moved.</p>
"""
        + s[s.index("<script>") :]
    )


def main():
    z, y = load()
    d = development()[0]
    t = truth(z, y)
    i, p = read(z, "strict", "cross")
    left, right, strength = pick(z, "strict", i)
    direct, cover, shot, cue = support(z, i, left, right)
    joint, flat, _ = distribution(p, left, right, rotate(z["live"][i]))
    risk = p["dist"] @ STATES
    with np.load(OUT / "elderberryupdate-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        change, keep = f["active"], f["keep"]
    x = grid(z)
    g = geometry(z["frame"], x[:, :4], np.arange(len(x)), z["seconds"][:, None] + OFF[:4] / 64)
    with np.load(OUT / "dahliavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        win = f["access"]
        assert np.isfinite(win[i]).all()
    n = len(i)
    hero = z["i"][i]
    r = z["r"][i]
    b = np.arange(n)
    mask = z["live"][i]
    rules = [
        ("Either · 79%", 0.79),
        ("Split · 68%", 0.68),
        ("Both · 14%", 0.14),
        ("Third · 50%", 0.50),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        swap = joint[:, 2] > joint[:, 1]
        src = np.where(swap, right, left)
        dst = np.where(swap, left, right)
        loss = z["lost"][i, src]
        enemy = z["lost"][i, dst]
        any_loss = (loss <= 128) ^ (enemy <= 128)
        which = (loss <= 128) & (enemy > 128)
        good = [any_loss, which, (loss <= 128) & (enemy <= 128), which][m]
        lag = np.minimum(loss, enemy)

        def score(q, m=m, swap=swap):
            split = q[b, 1 + swap.astype(int)]
            return [q[:, 1] + q[:, 2], split, q[:, 3], split][m]

        prob, ref = score(joint), score(flat)
        eligible = cover.any(1) if m == 3 else mask.any(1)
        ids = b[(prob >= cut) & eligible]
        assert mask[ids, src[ids]].all()
        take = ids[first(r[ids], z["tick"][i[ids]], prob[ids])]
        take = take[np.argsort(-prob[take], kind="stable")]
        s = take[good[take]]
        lead = lag[s]
        assert 0 < len(s) < len(take)
        stat = bootstrap(d, r[take])(good[take].astype(float))
        rows.append(
            dict(
                mode=name,
                n=len(take),
                eligible=len(np.unique(r[eligible])),
                hits=len(s),
                false=len(take) - len(s),
                mean=float(prob[take].mean()),
                rate=good[take].mean(),
                low=float(stat["low"]),
                high=float(stat["high"]),
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                product=ref[take].mean(),
                with_cover=int(cover[take].any(1).sum()),
                helpers=int(cover[take].sum()),
                hit_target=int(
                    sum(
                        y["tag"][i[q], h] == (right[q] if h < 5 else left[q]) % 5
                        for q in take
                        for h in np.flatnonzero(cover[q])
                    )
                ),
            )
        )
        a0 = x[i[take], 3, src[take]]
        b0 = x[i[take], 3, dst[take]]
        design = np.c_[
            a0[:, 5] / 50,
            b0[:, 5] / 50,
            np.linalg.norm(a0[:, :3] - b0[:, :3], axis=1) / 700,
            z["live"][i[take]].reshape(-1, 2, 5).sum(2),
            z["plant"][i[take]],
            a0[:, 7] / 4000,
            b0[:, 7] / 4000,
        ]
        cost = cdist(design, design)
        series = d.series.to_numpy()[r[take]]
        cost[series[:, None] == series] = np.inf
        neighbor = cost.argmin(1)
        assert (series != series[neighbor]).all()
        near = neighbor + len(cases)
        printed = set()
        for j, other in zip(take, near, strict=True):
            u = i[j]
            entry = d.iloc[r[j]]
            a, c, k = map(int, (src[j], dst[j], hero[j]))
            third = k if k not in (a, c) else -1
            live = z["live"][u]
            assert live[a] and live[c] and live[k]
            close = list(dict.fromkeys([a, c, k]))
            layers = [slot for slot in range(10) if live[slot] and slot not in close] + close
            pose = x[u, :4].transpose(1, 0, 2)
            tags = np.zeros((10, 4, 4), int)
            tags[:, :, 0] = pose[:, :, 5]
            opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
            tags[:, :, 1] = (g[u, :, :, :, 3] * opp).any(2).T
            tags[:, 2:, 2:] = z["packets"][u, :, :, 4:][:, :, ::-1]
            actions = np.full((10, 4), "—", dtype="U5")
            actions[:, 2:] = np.where(z["packets"][u, :, :, 0], "Fired", "—")

            call = [
                f"Exactly one of {role(a)} and {role(c)} falls.",
                f"{role(a)} falls and {role(c)} survives.",
                f"{role(a)} and {role(c)} both fall.",
                f"{role(a)} falls and {role(c)} survives.",
            ][m]
            out = []
            for j0 in np.argsort(z["lost"][u], kind="stable"):
                tick = z["lost"][u, j0]
                if tick > 128 or not live[j0]:
                    continue
                if not out and t["killer"][u] < 10:
                    out.append(f"{role(t['killer'][u])} kills {role(j0)} at +{tick / 64:.3f} s")
                else:
                    out.append(f"{role(j0)} falls at +{tick / 64:.3f} s")
            if not out:
                out.append("No further casualties")
            lines = []
            for h in np.flatnonzero(cover[j]):
                target = right[j] if h < 5 else left[j]
                lines.append(f"{role(h)} to {role(target)}")
                hit = y["tag"][u, h] == target % 5
                check = (
                    f"first dealt damage to {role(target)} at +{y['lag'][u, h] / 64:.3f} s"
                    if hit
                    else f"no unique first hit dealt to {role(target)}"
                )
                out.append(f"{role(h)} {check}")
            if keep[u]:
                out.append(f"T win estimate at +.50 s {change[u]:.1%}")
            out.append("T won the round" if entry.win else "CT won the round")
            observed = x[u, 3:].transpose(1, 0, 2).copy()
            end = np.where(observed[:, :, 5] > 0, np.arange(17), -1).max(1)
            assert np.array_equal(end >= 0, live)
            for f in range(1, 17):
                lost = observed[:, f, 5] <= 0
                observed[lost, f] = observed[lost, f - 1]
            answers.append(
                dict(
                    ok=bool(good[j]),
                    text=" · ".join(out),
                    end=end.tolist(),
                    wide=screen(observed, np.flatnonzero(live)),
                    close=screen(observed, close),
                )
            )

            note = f"Product {ref[j]:.1%} · Extra lines " + (", ".join(lines) if lines else "none") + "."
            plant = "Planted" if z["plant"][u] else "Before plant"
            value = f"{plant} · T win {win[u]:.1%}."
            cases.append(
                dict(
                    mode=m,
                    near=int(other),
                    match=" vs ".join(entry.pair.upper().split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {z['seconds'][u]:.2f}s after freeze",
                    p=float(prob[j]),
                    hit=f"{role(k)} killed {role(z['j'][u])}",
                    call=call,
                    t=role(min(a, c)),
                    ct=role(max(a, c)),
                    names=names,
                    src=a,
                    dst=c,
                    ally=third,
                    action=actions.tolist(),
                    fire=risk[j].tolist(),
                    die=p["fate"][j, :, 2].tolist(),
                    order=layers,
                    wide=screen(pose, np.flatnonzero(live)),
                    close=screen(pose, close),
                    tags=tags.tolist(),
                    value=value,
                    live=live.tolist(),
                    note=note,
                )
            )
            if good[j] not in printed:
                printed.add(good[j])
                print(
                    m,
                    u,
                    cases[-1]["match"],
                    cases[-1]["meta"],
                    cases[-1]["hit"],
                    call,
                    prob[j],
                    note,
                    value,
                    answers[-1]["text"],
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "irisdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "iris.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
