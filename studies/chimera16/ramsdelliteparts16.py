"""Ramsdellite. Separate first shots by currently quiet rivals.

At 250 ms, primary comparison of Onset and Frozen. Score the first
quiet rival to fire by identity and time, irrespective of target.
Both models know who is quiet right now. Also compare to the broader
race models when *all* living rivals qualify, so the targets match.
Include blocked lines, further time points and series uncertainty.
All development only. These are not claims about seeing or hearing.
"""

import pandas as pd
from ramsdelliteonset16 import FILE, labels, truth
from ramsdellitescore16 import OUT, STEP, actor, assess_one, development, gather, models, read


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    live, time = labels(z)
    y = truth(time)
    rows = []
    for s in ("strict", "teams", "maps"):
        p = gather(FILE, z, s)
        other = models(z, s)
        for t in STEP:
            m = (z["dt"] == t) & live.any(1)
            quiet = live.sum(1) == z["live"].sum(1)
            masks = {"tick" + str(t): m}
            if t == 16:
                masks.update(quiet=m & quiet, active=m & ~quiet, blocked=m & z["blocked"], many=m & (live.sum(1) > 1))
            elif s != "strict":
                continue
            for tag, h in masks.items():
                for j, task in enumerate(["fire", "hit", "trade"]):
                    a = y[:, j]
                    full = {k: v[:, j] for k, v in p.items()}
                    if tag == "quiet":
                        full.update({k + "_all": other[k][:, j] for k in ("period", "rhythm", "blank")})

                    def report(name, b, v, task=task, h=h, tag=tag, s=s):
                        assess_one(rows, z, frame, s, h, tag, task + name, b, v, "onset")

                    report("_clock", a, full)
                    report("_actor", actor(a), {k: actor(q) for k, q in full.items()})
                    report("_soon", a[:, :10].sum(1), {k: v[:, :10].sum(1) for k, v in full.items()})
            print(s, t, m.sum(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "ramsdelliteparts.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
