"""Phosgenite. Review a trade or a second victim, development only."""

import json

import numpy as np
import pandas as pd
from anglesitedeck16 import name
from anglesitedeck16 import page as template
from phosgenitebridge16 import FILE as BRIDGE
from phosgenitescore16 import FILE, OUT, development, read


def page():
    s = template().replace("Anglesite", "Phosgenite").replace("Who gets the bomb next?", "Who follows up?")
    s = s.replace("First pickup by 20 s", "Makes the trade").replace("Plant by 20 s", "Second victim")
    s = s.replace("Pick up first and plant", "First victim").replace(" Dashes indicate CT slots.", "")
    return (
        s[: s.index("<p>At wound")]
        + """<p>At two seconds after a wound, consider the next unique opposing gun kill
within two more seconds. Can a teammate of the victim trade it within 1.5 seconds?
Can the same killer catch a second player in that window? Predict the teammate or
the next victim. No unique kill, no follow-up, or a different player counts as a miss.
Review only the first call per round. All information is for spectator review.</p>"""
        + s[s.index("</details>") :]
    )


def main():
    z, _ = read()
    frame = development()[0].iloc[z["r"]]
    groups = []
    results = []
    with np.load(FILE) as f, np.load(BRIDGE) as h:
        for a in ("r", "tick"):
            np.testing.assert_array_equal(f[a], z[a])
            np.testing.assert_array_equal(h[a], z[a])
        p = f["p"][:, :20].reshape(-1, 10, 2)
        first = f["first"].reshape(-1, 2, 5, 5, 2).sum((2, 4))[:, ::-1].reshape(-1, 10)
        win = h["named"]
        old = f["previous"]
    for kind, j, cut in [
        ("Trade", 0, 0.08),
        ("Trade", 0, 0.15),
        ("Second victim", 1, 0.05),
        ("Second victim", 1, 0.10),
    ]:
        a = p[:, :, j]
        top = a.max(1)
        actor = a.argmax(1)
        sel = np.flatnonzero(top >= cut)
        calls = sel[np.unique(z["r"][sel], return_index=True)[1]]
        who = z["second" if j else "back"]
        lag = z["lag"] + z["again" if j else "delay"]
        hit = who == actor
        rows = []
        for i in calls[np.argsort(-top[calls])]:
            rec = frame.iloc[i]
            friends = []
            for u in np.flatnonzero(z["live"][i]):
                x = z["x"][i, 0, u]
                flags = [f"{int(x[5])} HP"]
                if z["kit"][i, u, 0]:
                    flags.append("C4")
                if z["activity"][i, u, 0] < 32:
                    flags.append("Fired")
                if x[14] > 0:
                    flags.append("Flash timer")
                hints = []
                for k, label in [
                    ("src", "First killer"),
                    ("dst", "First victim"),
                    ("back", "Traded"),
                    ("second", "Second victim"),
                ]:
                    if u == z[k][i]:
                        hints.append(label)
                friends.append(
                    [
                        name(u),
                        " · ".join(flags),
                        x[5] / 100,
                        min(1, x[7] / 10000),
                        " · ".join(hints) or "Outside sequence",
                        *p[i, u],
                        first[i, u],
                    ]
                )
            story = []
            if z["src"][i] >= 0:
                story.append(f"{name(z['src'][i])} killed {name(z['dst'][i])} at +{z['lag'][i] / 64:.2f} s")
                if z["second"][i] >= 0:
                    story.append(f"{name(z['second'][i])} fell next to the same killer")
                if z["back"][i] >= 0:
                    story.append(f"{name(z['back'][i])} traded after {z['delay'][i] / 64:.2f} s")
            else:
                story.append("No unique opening kill in the window")
            story.append(("T" if z["win"][i] else "CT") + " won")
            rows.append(
                dict(
                    meta=f"{rec.pair} · {rec['map']} · R{rec['round']} · Tick {z['tick'][i]}",
                    a=name(actor[i]),
                    b="",
                    pick=kind,
                    p=top[i],
                    lines="next fight",
                    friends=friends,
                    team=f"Any trade {p[i, :, 0].sum():.1%} · Any double {p[i, :, 1].sum():.1%}",
                    odds=f"T win {win[i]:.1%} · Earlier model {old[i]:.1%}",
                    result=" · ".join(story),
                    ok=bool(hit[i]),
                )
            )
        hits = hit[calls]
        lead = lag[calls][hits] / 64
        assert 0 < hits.sum() < len(calls)
        avg = top[calls].mean()
        groups.append(dict(name=f"{kind} ≥{cut:.0%}", rows=rows, hits=int(hits.sum()), avg=avg, metric=5 + j))
        q = next(v for v in rows if v["ok"])
        print(q["meta"], q["a"], q["p"], q["result"])
        results.append(
            dict(
                kind=kind,
                cut=cut,
                n=len(calls),
                rounds=len(np.unique(z["r"])),
                hits=hits.sum(),
                miss=(~hits).sum(),
                expected=avg,
                rate=hits.mean(),
                median=np.median(lead),
                one=(lead >= 1).sum(),
            )
        )
    path = OUT / "dueldesk_local" / "phosgenite.html"
    path.parent.mkdir(exist_ok=True)
    data = json.dumps(groups, default=float, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(page().replace("__DATA__", data))
    df = pd.DataFrame(results)
    df.to_csv(OUT / "phosgenitedeck.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
