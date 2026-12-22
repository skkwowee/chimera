"""Danburite. First preplant spectator alerts. Direct casualty head
except the late subset. Ties count for either name. Development.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from danburitefight16 import path
from danburitescore16 import OUT, combine, read, setup


def calls():
    z, b, u, _, _ = setup()
    race = read(u, "strict", "race")
    p = read(u, "strict", "reply", path)
    state = combine(race)
    z["pulse"] = pulses(z)
    delay = b["delay"]
    clock = race[:, :15].reshape(-1, 5, 3)
    named = b["victim"] > 0
    safe = named & ~b["trade"]
    risk = p[:, 24:44:2]
    back = p[:, 25:44:2]
    late = (p[:, 76:96] - p[:, 116:136]).reshape(-1, 2, 10).sum(1)
    tests = [
        ("loss", 0.60, risk, safe),
        ("late", 0.20, late, safe & (delay[:, None] >= 128)),
        ("reply", 0.10, back, b["trade"]),
        ("carrier", 0.35, risk * b["items"][..., 0], safe),
    ]
    for key, cut, q, y in tests:
        score = q.max(1)
        eligible = np.flatnonzero(score >= cut)
        a = eligible[first(z["r"][u[eligible]], z["tick"][u[eligible]], score[eligible])]
        i = q[a].argmax(1)
        assert b["live"][a, i].all()
        yield dict(
            z=z,
            rows=u[a],
            key=key,
            cut=cut,
            p=score[a],
            i=i,
            ok=y[a, i],
            state=state[a],
            direct=race[a, 20],
            times=clock[a],
            lead=delay[a],
            duration=b["duration"][a],
            lost=named[a],
            delay=delay[a],
            trade=b["trade"][a],
            reply=b["reply"][a],
            killer=b["killer"][a],
            odds=np.stack([risk[a], back[a], late[a]], 2),
            win=b["win_t"][a],
            event=b["event"][a],
            rounds=len(np.unique(z["r"][u])),
        )


def main():
    rows = []
    for g in calls():
        z = g["z"]
        a, ok = g["rows"], g["ok"]
        lead = g["lead"][ok]
        no_loss = z["dead_ext"][a].min(1)[ok] >= 64
        assert np.isfinite(lead).all()
        wrong = g["lost"].any(1) & ~ok
        no_plant = g["event"] != 0
        own = (g["i"] < 5) == g["win"]
        rows.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                rounds=g["rounds"],
                calls=len(a),
                hits=ok.sum(),
                misses=(~ok).sum(),
                coverage=len(a) / g["rounds"],
                expected=g["p"].mean(),
                rate=ok.mean(),
                median=np.median(lead) / 64 if len(lead) else np.nan,
                second=(lead >= 64).sum(),
                clear=((lead >= 64) & no_loss).sum(),
                other_first_on_miss=wrong.sum(),
                absent=no_plant.sum(),
                wins=own[ok].sum(),
                misswin=own[~ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "danburitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
