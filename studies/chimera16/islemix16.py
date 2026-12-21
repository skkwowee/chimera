"""Does the network identify the right pair even if timing is wrong?

Hold the previous first-kill rate and direction fixed, replacing only
the unordered duel probabilities. Also test each timing bin separately,
normalizing pair probabilities within each bin. Compare on development
pauses to timing and pressure references and apply the soft site weight
from isleearly with and without a carrier. The latter sensitivity was
suggested by weaker results on unheld clocks. All schedules exploratory.
"""

import numpy as np
import pandas as pd
from edgejoint16 import combine
from focalprice16 import forecast, parts, readout
from history16 import OUT, development
from isleearly16 import fixed
from isleearly16 import path as prior
from islegrid16 import FILE, SPLITS
from islescore16 import total
from islestretch16 import STEPS, path
from order16 import weights
from scipy.special import expit, logit
from tidetail16 import intervals


def main():
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        r0 = f["r"]
        pos = f["pos"][:, 0]
        delay = f["delay"][:, 0]
    for split in SPLITS:
        v = readout(split)
        r = v["r"]
        ix = np.searchsorted(r0, r)
        np.testing.assert_array_equal(r, r0[ix])
        n = len(r)
        old = v["pressure"]
        a, _, c = parts(old)
        frame = d.iloc[r]
        with np.load(prior(split)) as f:
            np.testing.assert_array_equal(f["r"], r)
            strength = fixed(f["distance"], f["rate"], f["progress"], f["team"])["strong"]
            held = np.isfinite(f["distance"])
            base = f["base"]
        with np.load(OUT / f"isleearly-{split}-win-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            win = {k: f[k] for k in ["gate", "strong", "tuned_soft"]}
        with np.load(OUT / f"islevalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            direct = f["direct"]
        with np.load(OUT / f"triggerjoint-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            hazard = f["time"].reshape(n, 2, 2, 50).sum(2)

        def score(p, base=base, strength=strength, direct=direct, v=v):
            diff = logit(forecast(p, v["values"]).clip(1e-8, 1 - 1e-8)) - logit(direct.clip(1e-8, 1 - 1e-8))
            return expit(base + strength * diff)

        np.testing.assert_allclose(score(old), win["strong"], atol=1e-7)
        win["held"] = np.where(held, win["strong"], win["gate"])
        target = np.zeros((n, 2, 50))
        one = np.flatnonzero(pos[ix] < 50)
        target[one, (delay[ix][one] >= 64).astype(int), pos[ix][one]] = 1
        time = dict(trigger=total(hazard))
        edge = dict(trigger=total(hazard.sum(1)), support=old)
        with np.load(path(split)) as f:
            np.testing.assert_array_equal(f["r"], r)
            for t in STEPS:
                q = f["q" + str(t)].astype(float)
                h = q[:, 0]
                time[str(t)] = total(h)
                graft = []
                for k in range(2):
                    mass, _, who = parts(total(hazard[:, k]))
                    _, pair, _ = parts(total(h[:, k]))
                    graft.append(combine(mass, pair, who)[:, :50])
                mix = np.stack(graft, axis=1)
                time["pair" + str(t)] = total(mix)
                law = total(h.sum(1))
                edge[str(t)] = law
                _, pair, who = parts(law)
                edge["pair" + str(t)] = combine(a, pair, c)
                win["net" + str(t)] = score(law)
                win["time" + str(t)] = score(total(mix.sum(1)))
                win["pair" + str(t)] = score(edge["pair" + str(t)])
                win["held_pair" + str(t)] = np.where(held, win["pair" + str(t)], win["gate"])
                win["both" + str(t)] = score(combine(a, pair, who))
        for task, bank, truth, refs in [
            ("time", time, total(target), ["trigger"]),
            ("edge", edge, total(target.sum(1)), ["trigger", "support"]),
            ("win", win, frame.win.to_numpy(), ["gate", "strong", "tuned_soft"]),
        ]:
            w = weights(frame) if task == "win" else np.full(n, 1 / n)
            err = {k: ((p - truth) ** 2).reshape(n, -1).sum(1) for k, p in bank.items()}
            for ref in refs:
                keys = [k for k in bank if k != ref]
                diff = np.stack([err[ref] - err[k] for k in keys], 1)
                ci = intervals(frame, w, diff)
                for j, k in enumerate(keys):
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            ref=ref,
                            model=k,
                            n=n,
                            base=w @ err[ref],
                            score=w @ err[k],
                            gain=w @ diff[:, j],
                            **{key: value[j] for key, value in ci.items()},
                        )
                    )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "islemix.csv", index=False, float_format="%.10f")
    print(report.query("split=='strict' and ref in ('gate','trigger')").iloc[:, :12].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
