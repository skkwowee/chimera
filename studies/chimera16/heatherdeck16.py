"""Heather. From the first casualty to both rosters at two seconds.
One qualifying call per round per list. Only forecasts at the kill are
visible before reveal. Future frames use a separate spatial scale.
"""

import json

import numpy as np
import pandas as pd
from balsadeck16 import screen
from cedarview16 import first
from dahliabank16 import K, V
from dahliadeck16 import page as shell
from dahliagrid16 import OFF, grid
from heatherscore16 import OUT, STATES, WEIGHTS, bootstrap, development, load, read, truth
from salalbank16 import geometry
from scipy.spatial.distance import cdist
from tarndeck16 import role


def page():
    s = shell().replace("Where is the next fight?", "Who survives the next exchange?")
    s = s.replace(" involved · ", " fall · ").replace("+' die'", "+' secure'")
    return (
        s[: s.index("<p>Offline spectator")]
        + """<p>Offline spectator review. Both teams appear.
Track both teams from this gun kill to two seconds later or the round ending.
Gold marks the killer when outside the ringed pair. All roster probabilities freeze at the pause.</p>
<p>Only names the sole player to die. The other ring selects the camera.
Both requires both named opponents to fall. Exactly two excludes any other loss.
Split requires one named player to fall and the other to live.
Next calls the first death and opposing shooter. Late requires that first death after one second.
Ties go to the lower victim slot. First deaths with no clear shooter count as misses on Next and Late.</p>
<p>For the first four lists Graph models the joint loss pattern. Compare with Independent.
For Next and Late use Sequence and compare with Neutral, which treats the shooter's later risk
like that of any other opponent. Lead is to the first required death.
Secure in the roster means a kill and survival. T win uses Access.
A shared outcome need not indicate a duel or a trade.</p>
<p>Eye is estimated after smoke and flash checks.
Gun and Step are nearby demo events without another friendly source in range in the same bin.
Fired marks own gunfire. The final two history bins each cover 125 ms.
The review connects recorded poses at 125 ms intervals. Paths omit walls and height.
A cross marks the last live sample. Cues cannot establish what a player perceived or why they moved.</p>
"""
        + s[s.index("<script>") :]
    )


def modes(p, q):
    dist = p["dist"]
    both = (dist @ (STATES[:, V] * STATES[:, K])).reshape(-1, 10, 5)
    exact = dist[:, WEIGHTS[V] + WEIGHTS[K]].reshape(-1, 10, 5)
    risk = dist @ STATES
    split = (risk[..., None] - both).clip(0, 1)
    return [dist[:, WEIGHTS, None], both, exact, split, q["extra"][:, :, :, :5].sum(1), q["extra"][:, 1, :, :5]]


def main():
    z, y = load()
    d = development()[0]
    t = truth(z, y)
    i, p = read(z, "strict", "graph")
    table = modes(p, read(z, "strict", "sequence")[1])
    base = modes(read(z, "strict", "independent")[1], read(z, "strict", "neutral")[1])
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
        ("Only · 54%", 0.54),
        ("Both · 18%", 0.18),
        ("Exactly two · 15%", 0.15),
        ("Split · 70%", 0.70),
        ("Next · 56%", 0.56),
        ("Late · 12%", 0.12),
    ]
    names = [role(k) for k in range(10)]
    cases, answers, rows = [], [], []
    for m, (name, cut) in enumerate(rules):
        score = table[m].astype(float)
        if m == 3:
            score = score * mask[:, K].reshape(-1, 10, 5)
        src = (score.max(2) * mask).argmax(1)
        pick = score[b, src].argmax(1)
        prob = score[b, src, pick]
        ref = base[m][b, src, pick]
        camera = pick if m else p["gun"][b, src, 5:10].argmax(1)
        dst = (1 - src // 5) * 5 + camera
        code = t["code"][i]
        loss = z["lost"][i, src]
        enemy = z["lost"][i, dst]
        ordered = (t["first"][i] % 10 == src) & (t["killer"][i] == dst)
        good = [
            code == WEIGHTS[src],
            (loss <= 128) & (enemy <= 128),
            code == WEIGHTS[src] + WEIGHTS[dst],
            (loss <= 128) & (enemy > 128),
            ordered,
            ordered & (loss > 64),
        ][m]
        lag = np.minimum(loss, enemy) if m in (1, 2) else loss
        ids = b[(prob >= cut) & mask.any(1)]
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
                eligible=len(np.unique(r[mask.any(1)])),
                hits=len(s),
                false=len(take) - len(s),
                mean=float(prob[take].mean()),
                rate=good[take].mean(),
                low=float(stat["low"]),
                high=float(stat["high"]),
                median=float(np.median(lead) / 64),
                one=int((lead >= 64).sum()),
                other_secure=int((y["fate"][i[s], dst[s]] == 2).sum()),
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
                f"Only {role(a)} falls.",
                f"{role(a)} and {role(c)} both fall.",
                f"Exactly {role(a)} and {role(c)} fall.",
                f"{role(a)} falls and {role(c)} survives.",
                f"{role(c)} kills {role(a)} for the first loss.",
                f"After one second {role(c)} kills {role(a)} for the first loss.",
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

            note = f"{'Independent' if m < 4 else 'Neutral'} {ref[j]:.1%} · Camera on {role(a)} and {role(c)}."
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
    table.to_csv(OUT / "heatherdeck.csv", index=False, float_format="%.9f")
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    dest = OUT / "dueldesk_local"
    dest.mkdir(exist_ok=True)
    (dest / "heather.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
