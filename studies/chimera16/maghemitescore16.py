"""Maghemite. Compare tactical transitions against independent forecasts.

Primary test is the trader and time at +250 ms, Chain versus
Direct. Include only readings with at least one living rival who
has not fired during the last 48 ticks. All rivals were quiet in
Clean. Mixed means at least one quiet and one recently active.
Blocked refers only to the killer's current geometric probes.
Deadlines, clocks, ties and targets match Ramsdellite. Compare
each binary, identity and timing forecast against its own
ground truth. Series intervals hold predictions fixed. Dev only.
"""

import pandas as pd
from maghemitechain16 import FILE, development, labels, read, truth
from ramsdelliteonset16 import FILE as BASE
from ramsdellitescore16 import OUT, STEP, actor, assess_one, gather


def sections(z, quiet, t):
    valid = (z["dt"] == t) & quiet.any(1)
    yield "tick" + str(t), valid
    if t == 16:
        allquiet = (quiet == z["live"]).all(1)
        yield "clean", valid & allquiet
        yield "mixed", valid & ~allquiet
        yield "many", valid & (quiet.sum(1) >= 2)
        yield "blocked", valid & z["blocked"]


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    quiet, times = labels(z)
    y = truth(times)
    rows = []
    first = times.min(2)
    for s in ("strict", "teams", "maps"):
        p = gather(FILE, z, s)
        ref = gather(BASE, z, s)
        p.update({k + "_prior": v for k, v in ref.items() if k in ("direct", "onset")})
        p["mean"] = (p["chain"] + p["direct"]) / 2
        for t in STEP:
            if t != 16 and s != "strict":
                continue
            for tag, m in sections(z, quiet, t):
                for j, endpoint in enumerate(("fire", "hit", "trade")):
                    a = y[:, j]
                    q = {
                        k: v[:, j]
                        for k, v in p.items()
                        if tag == "tick16" or k in ("chain", "direct", "damage", "who", "when", "onset_prior")
                    }

                    def report(name, actual, pred, s=s, m=m, tag=tag, endpoint=endpoint):
                        assess_one(rows, z, frame, s, m, tag, endpoint + name, actual, pred, "chain")

                    report("_clock", a, q)
                    report("_actor", actor(a), {k: actor(v) for k, v in q.items()})
                    report("_soon", a[:, :10].sum(1), {k: v[:, :10].sum(1) for k, v in q.items()})
                    if tag == "tick16":
                        report("_any", 1 - a[:, 30], {k: 1 - v[:, 30] for k, v in q.items()})
            if s == "strict":
                eligible = (z["dt"] == t) & quiet.any(1)
                v = first[eligible]
                print(t, len(v), (v < 999).sum(0), (v[:, 1] < v[:, 0]).sum(), (v[:, 2] < v[:, 1]).sum(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "maghemitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
