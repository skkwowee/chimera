"""Two living allies, one death, ordered support forecasts.

Show three friendly tracks from immediately after an ally dies.
X is a possible first responder. The focal player Y has no sight
estimate at the last three samples and no recent shot. The first
crossing per round uses only current forecasts to select X and Y.
Estimate before future contacts. The opponent never appears. These
offline drills cannot recover hearing, communications or intent.
All estimates come from development series held out of the fit.
"""

import json

import numpy as np
import pandas as pd
from alderdeck16 import MODES as OLD
from alderdeck16 import page as shell
from cedarview16 import first
from history16 import OUT, development
from leanwarn16 import bounds
from refugegrid16 import read
from scipy.spatial.distance import cdist
from tarndeck16 import role

MODES = ["Follow-up shot · 20%", "Both make contact · 10%", "You trade · 4%", "Trade after two deaths · 3%"]


def page():
    s = shell()
    for before, after in zip(OLD, MODES, strict=True):
        s = s.replace(f">{before}</option>", f">{after}</option>")
    s = s.replace("Your first shot after a loss", "Trading as a pair")
    s = s.replace("Can you get a shot off before you take damage?", "Can you reach the fight in time to help?")
    s = s.replace(
        "['Hit first','Same rival','Trade and live','Linked loss']",
        "['You fire next','Both contact','You trade','After two losses']",
    )
    s = s.replace("110px 1fr 46px", "120px 1fr 43px")
    s = s.replace("const color=k?", "const color=k===2?'#97a7c8':k?")
    s = s.replace("Teammate</span>", "Partner</span> · <span style='color:#97a7c8'>Fallen ally</span>")
    s = s.replace("The teammate stops at their last live sample.", "The fallen ally stops at their last live sample.")
    s = s.replace("units apart", "units from partner")
    s = s.replace("Break down the forecast", "Compare both players")
    s = s.replace("g.early+' matches, your first shot or hit", "g.early+' matches, your partner’s contact")
    s = (
        s[: s.index("<p>The clock stops")]
        + """
<p>Your partner is green. Contact here means dealing or taking gun damage
involving the pale blue ally’s killer. Track the next two seconds after
the death or until round end. The first call means your first shot
after the pause comes after your partner’s contact. It may be directed
elsewhere. Both contact requires your partner to make contact before
you. A trade requires you to kill that same opponent by gun after your
partner’s contact, staying alive through the tick. The last call also
requires your partner to die before your trade.</p>
<p>The colored pulses are your estimated cues. Compare your movement
with the green path before revealing the outcome. The bars are separate,
overlapping estimates. Each list uses its first qualifying call in each
round. One second is 64 ticks. No result can establish that you saw
or heard a cue or should have followed your partner.</p></main>
"""
        + s[s.index("<script>") :]
    )
    assert "k===2?" in s and "Partner</span>" in s and "You fire next" in s
    return s


def tracks(z, t, x, y):
    age = int(t["age"][y])
    e = t["e"][y]
    ticks = [-64, -32, -8, age - 8, age]
    ix = z["off"].searchsorted(ticks)
    np.testing.assert_array_equal(z["off"][ix], ticks)
    slots = [t["i"][y], t["i"][x], t["j"][y]]
    assert len(set(slots)) == 3 and len(set(i // 5 for i in slots)) == 1
    h = z["x"][e, ix][:, slots].transpose(1, 0, 2).copy()
    if t["tick"][y] == t["death"][y]:
        h[2, 3] = z["x"][e, z["off"].searchsorted(-1), slots[2]]
    assert h[2, 4, 5] == 0 and (h[:2, :, 5] > 0).all() and h[2, 3, 5] > 0
    h[2, 4] = h[2, 3]
    xy = h[:, :, :2] - h[0, -1, :2]
    a = np.deg2rad(h[0, -1, 3])
    c, b = np.cos(a), np.sin(a)
    xy = xy @ np.array([[b, -c], [-c, -b]])
    xy -= (xy.min((0, 1)) + xy.max((0, 1))) / 2
    xy = xy / max((abs(xy) / [140, 87]).max(), 0.5) + [170, 117]
    rot = h[0, -1, 3] - h[:, :, 3]
    gap = np.linalg.norm(h[0, :, :3] - h[1, :, :3], axis=1)
    diff = abs((h[0, :, 3] - h[1, :, 3] + 180) % 360 - 180)

    def ints(v):
        return np.rint(v).astype(int).tolist()

    return dict(
        trails=ints(np.concatenate([xy, rot[:, :, None]], 2)),
        gap=ints(gap),
        diff=ints(diff),
        labels=[f"{(v - age) / 64:+.3f}s" for v in ticks[:4]] + ["Pause"],
    )


def result(t, x, y, z, entry):
    events = []
    for slot, label in [(x, role(t["i"][x])), (y, "You")]:
        for k, action in [
            ("fire", "fired"),
            ("from_killer", "took damage from the killer"),
            ("answer", "hit the killer"),
            ("wait", "traded"),
            ("selfdeath", "died"),
        ]:
            if t[k][slot] < 999:
                tick = t[k][slot]
                events.append((tick, f"+{tick} {label} {action}"))
        if not t["link"][slot]:
            events.append((1000, f"{label} had no gun damage with the killer"))
    info = [v for _, v in sorted(events)]
    if not t["dead"][y]:
        info.append("You survived the window")
    if z["tick"][t["e"][y]] + z["remaining"][t["e"][y]] < t["death"][y] + 128:
        info.append("Round ended early")
    info.append("T won" if entry.win else "CT won")
    return " · ".join(info)


def main():
    d = development()[0]
    with np.load(OUT / "sumacview-local.npz") as f:
        u = dict(f)
    with np.load(OUT / "cedarviewlink-local.npz") as f:
        t = dict(f)
    z = read()
    r, e = u["r"], u["e"]
    a, b = u["x"], u["y"]
    for idx in (a, b):
        np.testing.assert_array_equal(e, t["e"][idx])
        np.testing.assert_array_equal(r, t["r"][idx])
    with np.load(OUT / "cedarview-cues-local.npz") as f:
        k = np.searchsorted(f["e"], t["e"])
        np.testing.assert_array_equal(f["e"][k], t["e"])
        cues = f["heard"][k, t["i"], :, ::-1].reshape(len(k), 6)
    allowed = u["blind"]
    np.testing.assert_array_equal(allowed, t["blind"][b])
    calls = [
        ("react", "gate_react", "fire", 0.20, "chance you fire after your partner makes contact"),
        ("tandem", "order_tandem", "delay", 0.10, "chance you both make contact, partner first"),
        ("cover", "gate_cover", "wait", 0.04, "chance you trade after your partner makes contact"),
        ("after", "gate_after", "wait", 0.03, "chance you trade after your partner also dies"),
    ]
    cases, answers, rows = [], [], []
    for mode, (goal, model, when, cut, desc) in enumerate(calls):
        p = u[model]
        good = u[goal]
        choices = np.flatnonzero(allowed & (p >= cut))
        ids = choices[first(r[choices], u["clock"][choices], p[choices])]
        hit = ids[good[ids]]
        lag = t[when][b[hit]]
        start = t["delay"][a[hit]]
        assert (lag > start).all() and (lag <= 128).all() and (start > 0).all()
        lo, hi = bounds(good[ids], d.series.to_numpy()[r[ids]])
        rows.append(
            dict(
                task="alert",
                mode=MODES[mode],
                eligible=len(np.unique(r[allowed])),
                n=len(ids),
                hits=len(hit),
                false=len(ids) - len(hit),
                forecast=float(p[ids].mean()),
                rate=len(hit) / len(ids),
                lo=float(lo),
                hi=float(hi),
                median=float(np.median(lag) / 64),
                early=int((start > 32).sum()),
                gap=float(np.median(lag - start) / 64),
                second=int((lag > 64).sum()),
                won=int(t["won"][b[hit]].sum()),
                tandem=int(u["tandem"][hit].sum()),
                cover=int(u["cover"][hit].sum()),
            )
        )
        order = ids[np.argsort(-p[ids], kind="stable")]
        i, j = a[order], b[order]
        features = np.c_[
            t["gap"][i] / 400,
            t["gap"][j] / 400,
            u["gap"][order] / 300,
            t["hp"][i] / 50,
            t["hp"][j] / 50,
            t["ready"][j],
            t["ready"][i],
            t["seen"][i],
            t["allies"][i] / 2,
            t["foes"][i] / 2,
            u["overlap"][order],
        ]
        distance = cdist(features, features)
        series = d.series.to_numpy()[r[order]]
        distance[series[:, None] == series] = np.inf
        closest = distance.argmin(1)
        assert (series[closest] != series).all()
        shown = set()
        for at, near in zip(order, closest + len(cases), strict=True):
            x, y = a[at], b[at]
            who, partner, dead = map(role, [t["i"][y], t["i"][x], t["j"][y]])
            entry = d.iloc[r[at]]
            seconds = (u["clock"][at] - z["start"][e[at]]) / 64
            since = t["clock"][y] - t["death"][y]
            assert 1 <= since <= 8
            state = "You have no recent shot or estimated visual contact."
            if t["flash"][y]:
                state += " Check flash impairment."
            elif not t["ready"][y]:
                state += " Check your clip and reload."
            action = "recently fired" if not t["quiet"][x] else "had no recent shot"
            prompt = f"{partner} has {t['hp'][x]:.0f} HP and {action}. You are {u['gap'][at]:.0f} units apart."
            if u["overlap"][at] > 0:
                note = "Your projected paths may expose you to the same lane in a quarter second. Where could you stop?"
            else:
                note = "Your projected angles have little overlap. Who could cover the first crossing?"
            ranking = (
                f"Possible step and gunfire bins for {partner} are {t['step24'][x]} and {t['gun24'][x]}."
                f" Yours are {t['step24'][y]} and {t['gun24'][y]}. Individual contact forecasts"
                f" are {t['fire_link'][x]:.1%} for {partner} and {t['fire_link'][y]:.1%} for you."
                f" The direct pair estimate for this drill is {u['p_' + goal][at]:.1%}."
            )
            laws = [float(u[key][at]) for _, key, *_ in calls]
            assert all(0 <= v <= 1 for v in laws)
            cases.append(
                dict(
                    mode=mode,
                    ranking=ranking,
                    near=int(near),
                    forecast=desc,
                    live=True,
                    ally=partner,
                    match=" vs ".join(name.upper() for name in entry.pair.split("|")),
                    meta=f"{entry['map'].title()} · Round {entry['round']} · {seconds:.2f}s after freeze",
                    play=f"You’re {who} with {t['hp'][y]:.0f} HP. {dead} died {since} ticks ago. Watch {partner}.",
                    state=state,
                    p=float(p[at]),
                    cues=cues[y].astype(int).tolist(),
                    prompt=prompt,
                    laws=laws,
                    note=note,
                    **tracks(z, t, x, y),
                )
            )
            answers.append(dict(ok=bool(good[at]), desc=result(t, x, y, z, entry)))
            if good[at] not in shown or at in (7762, 2521, 45091):
                shown.add(good[at])
                print(at, mode, cases[-1]["match"], cases[-1]["meta"], cases[-1]["play"], laws, answers[-1]["desc"])
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "sumacdeck.csv", index=False, float_format="%.9f")
    print(table.to_string(index=False))
    payload = json.dumps([cases, answers, rows], allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = OUT / "dueldesk_local"
    folder.mkdir(exist_ok=True)
    (folder / "sumac.html").write_text(page().replace("__DATA__", payload))


if __name__ == "__main__":
    main()
