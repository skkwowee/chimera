"""Ramsdellite. Score the time and identity of a firing response.

Development only, per reading and first eligible kill per round.
Primary test at tick 16, 31-way fire Brier for Rhythm vs Blank.
Test also when no currently living rival has fired in 0.75 s.
A first shot can go anywhere. Hit and trade require targeting
the original killer. Keep shooting, hit and trade separate.
Series bootstrap intervals keep the predictions fixed.
"""

import numpy as np
import pandas as pd
from hausmannitescore16 import FILE as GATE
from hausmannitescore16 import STEP, assess_one, decode, gather
from ramsdellitepulse16 import FILE as PULSE
from ramsdellitepulse16 import histories
from ramsdellitetime16 import FILE, OUT, development, next_events, read, truth


def actor(q):
    return np.c_[q[:, :30].reshape(-1, 6, 5).sum(1), q[:, 30]]


def recent(z):
    f = np.arange(5) + 5 * (z["killer"][:, None] < 5)
    v = histories(z)[0][np.arange(len(f))[:, None], f]
    return (z["live"] & (v[:, :, 5] > 0)).any(1)


def models(z, s):
    return gather(FILE, z, s) | gather(PULSE, z, s)


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    y = truth(next_events(z))
    firing = recent(z)
    rows = []
    for s in ("strict", "teams", "maps"):
        p = models(z, s)
        h = gather(GATE, z, s)
        for t in STEP:
            here = z["dt"] == t
            masks = {"tick" + str(t): here}
            if t == 16:
                masks.update(quiet=here & ~firing, active=here & firing)
            if t == 16 and s == "strict":
                masks.update(blocked=here & z["blocked"], multiple=here & (z["live"].sum(1) > 1))
            for tag, m in masks.items():
                for j, task in enumerate(["fire", "hit", "trade"]):
                    if t != 16 and s != "strict":
                        continue
                    a = y[:, j]
                    full = {k: q[:, j if q.shape[1] == 3 else 0] for k, q in p.items() if j == 2 or q.shape[1] == 3}
                    if tag != "tick16":
                        full = {
                            k: v
                            for k, v in full.items()
                            if k in ("rhythm", "blank", "spray", "period", "direct", "frozen", "wrong", "lag", "muted")
                        }

                    def report(name, b, v, task=task, m=m, tag=tag, s=s):
                        assess_one(rows, z, frame, s, m, tag, task + name, b, v, "rhythm")

                    report("_clock", a, full)
                    ids = {k: actor(v) for k, v in full.items()}
                    if j == 2:
                        ids.update({k + "_event": decode(h[k])["actor"] for k in ("direct", "stage")})
                    report("_actor", actor(a), ids)
                    report("_soon", a[:, :5].sum(1), {k: v[:, :5].sum(1) for k, v in full.items()})
                    if tag == "tick16":
                        report("_any", 1 - a[:, 30], {k: 1 - v[:, 30] for k, v in full.items()})
            print(s, t, here.sum(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ramsdellitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
