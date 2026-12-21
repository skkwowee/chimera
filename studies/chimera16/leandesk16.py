"""Local replay clock desk. Show routes at first warning and isolate the answer key."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development


def main():
    d, h, _, _ = development()
    with np.load(OUT / "leanwarn-local.npz") as z:
        r, end, p, delay, clock = [z[k] for k in ("r", "end", "p", "delay", "clock")]
    with np.load(OUT / "leanclock-local.npz") as z:
        left, dist, leg, held = [z[k][r] for k in ("left", "travel", "skip", "held")]
    assert len(r) == 140 and (dist.min(1) / 220 + 3.2 > left).all()
    origin = dist - leg
    np.testing.assert_allclose(origin[:, 0], origin[:, 1], atol=1e-5)
    np.testing.assert_array_equal(origin[held], 0)
    with np.load(OUT / "pressgrid-local.npz") as z:
        inv = z["carrier"][r]
        alive = z["live"][r]
    np.testing.assert_array_equal(held, inv.any(1))
    np.testing.assert_array_equal(alive, h[r, -1, :, 5] > 0)
    answers = []
    cases = []
    for i, j in enumerate(r):
        f = d.iloc[j]
        owner = int(inv[i].argmax() + 1) if held[i] else 0
        cases.append(
            dict(
                match=" vs ".join(a.upper() for a in f.pair.split("|")),
                map=f["map"].title(),
                rnd=int(f["round"]),
                left=int(left[i]),
                owner=owner,
                t=int(alive[i, :5].sum()),
                ct=int(alive[i, 5:].sum()),
                origin=float(origin[i, 0]),
                legs=leg[i].tolist(),
                pred=1 - float(p[i]),
            )
        )
        answers.append(
            dict(
                end=round(float(end[i]), 2),
                clock=bool(clock[i]),
                winner="T" if f.win else "CT",
                plant=round(float(delay[i]), 2) if np.isfinite(delay[i]) else None,
            )
        )
    assert sum(x["winner"] == "T" for x in answers) == 2
    assert sum(x["plant"] is not None for x in answers) == 2
    stats = []
    for speed in (180, 220, 250):
        mask = dist.min(1) / speed + 3.2 > left
        stats.append(
            dict(
                speed=speed,
                n=len(r),
                still_flagged=mask.sum(),
                ct=(1 - d.win.to_numpy()[r][mask]).sum(),
                plants=np.isfinite(delay[mask]).sum(),
                clock_end=clock[mask].sum(),
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "leandesk.csv", index=False)
    payload = json.dumps(dict(cases=cases, answers=answers), allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    tpl = Path(__file__).with_suffix(".html").read_text()
    assert tpl.count("__CLOCK_DATA__") == 1
    out = OUT / "dueldesk_local" / "clock.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(tpl.replace("__CLOCK_DATA__", payload))
    for c, a in list(zip(cases, answers, strict=True))[:2]:
        print(c, a)


if __name__ == "__main__":
    main()
