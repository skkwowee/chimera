"""Stop every link at the same first gun death or deadline.
Score the marked point process as time, victim and shooter given victim."""

import crocoiteeuclasekyaniteshot16 as shot
import crocoiteeuclasekyaniteturn16 as turn
import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseindigoscore16 import OUT, SPLITS, load, score


def decompose(b):
    n = len(b["s"])
    i = np.arange(n)
    lag = np.where(b["alive"], b["lag"], 129)
    u = lag.argmin(1)
    t = lag.min(1)
    event = t <= 128
    proper = (lag == t[:, None]).sum(1) == 1
    ok = ~event | proper
    v = b["y"][i, u].argmax(1)
    assert b["y"][i[event], u[event], v[event]].all()
    h = ((t - 1) // 32).clip(0, 3)
    duration = (t[:, None] - 32 * np.arange(4)).clip(0, 32) / 32

    def cost(rate):
        rate = rate.astype(float)
        link = rate[i, :, :, h]
        intensity = rate.sum((1, 2))
        hazard = (intensity * duration).sum(1)
        total = intensity[i, h]
        actor = link[i, u].sum(1)
        pair = link[i, u, v]

        def log(a):
            return event * np.log(a.clip(min=1e-30))

        time = hazard - log(total)
        victim = log(total) - log(actor)
        identity = log(actor) - log(pair)
        nll = hazard - log(pair)
        np.testing.assert_allclose(time + victim + identity, nll, atol=1e-10)
        return np.c_[time, victim, identity, nll, (np.exp(-intensity.sum(1)) - (~event)) ** 2]

    print("tied", sum(~ok), "events", sum(event & ok))
    return cost, ok, event


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    cost, ok, event = decompose(b)
    groups = units(dict(r=ids), r, dict(all=ok, events=ok & event))
    rows = []
    for bank, panel, refs in [(turn, "turn", ["pad", "move", "turn"]), (shot, "shot", ["zero", "shot"])]:
        with np.load(bank.FILE) as a:
            for split in SPLITS:
                values = {m: cost(a[split + "_" + m + "_rate"]) for m in bank.MODES}
                for ref in refs:
                    score(
                        rows,
                        d,
                        {"all": groups["all"]},
                        split,
                        panel,
                        values,
                        ["time", "victim", "identity", "nll", "quiet"],
                        ref,
                    )
                    score(
                        rows,
                        d,
                        {"events": groups["events"]},
                        split,
                        panel,
                        {k: v[:, 1:3] for k, v in values.items()},
                        ["victim", "identity"],
                        ref,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyanitefirst.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
