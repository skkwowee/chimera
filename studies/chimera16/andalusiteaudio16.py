"""Andalusite. Which event clocks predict a subsequent exchange?

Primary is personal damage over the next two seconds for every
live slot at the injury. Compare accurate and eight-tick gun times
while retaining counts. Refit on no additional channels and on
coarse and exact times. Quiet includes a nearby gun cue but no
personal fire or current estimated sight of any opponent. Subgroups
are fixed by the inputs. Refit checks on teams and maps, series
intervals condition on predictions. Replay only.
"""

import numpy as np
import pandas as pd
from andalusiteear16 import MAIN, SPLITS, TEST, path
from andalusitesound16 import BANK
from axinitepair16 import load
from axiniteprice16 import OUT, bootstrap, common, data, development, prices
from tourmaliniteprice16 import joint


def main():
    z = load()
    late = data()
    x = common(late)
    d = development()[0]
    with np.load(BANK) as f:
        for k in ("r", "tick", "age", "v"):
            np.testing.assert_array_equal(f[k], z[k])
        near = f["near"][:, :, 1].any(2)
        own = f["own"].any(2)
    m = z["age"] == 32
    np.testing.assert_array_equal(z["r"][m], late["r"])
    live = z["ten_live"]
    assert not near[~live].any()
    quiet = near & ~own & ~z["edge"][..., 13].any(2)
    sub = {}
    for a in (0, 16, 32):
        for group, flag in dict(all=live, near=near, quiet=quiet, personal=own).items():
            mask = flag & (z["age"][:, None] == a)
            sub[a, group] = mask, bootstrap(d, z["r"][np.where(mask)[0]])
    win = bootstrap(d, z["r"][m])
    rows = []
    for s in SPLITS:
        _, roll = prices(late, s, x)
        models = {}
        for k in MAIN + (TEST if s == "strict" else ()):
            with np.load(path(s, k)) as f:
                for key in ("r", "v", "tick", "age"):
                    np.testing.assert_array_equal(f[key], z[key])
                p = f["actor"].astype(float)
                v = f["hit"].astype(float)
                q = joint(late, f["late"].astype(float))[0]
            pred = {"win": (roll(q) - late["win"]) ** 2}
            pred["pair"] = (((v - z["edge_y"][..., 1]) ** 2) * z["valid"]).sum(2) / z["valid"].sum(2).clip(1)
            for task, j in (("shot", 3), ("hit", 6), ("fast", 5), ("trade", 10), ("death", 2)):
                pred[task] = (p[:, :, j] - z["ten_y"][:, :, j]) ** 2
            models[k] = pred
        for model in ("exact", "own", "both", "steps") if s == "strict" else ("exact",):
            for ref, b in models.items():
                if model == ref or (model != "exact" and ref not in ("exact", "empty", "own")):
                    continue
                for task, loss in models[model].items():
                    for (a, group), (mask, stat) in sub.items():
                        if task == "win":
                            if a != 32 or group != "all":
                                continue
                            mask = slice(None)
                            stat = win
                        v, old = loss[mask], b[task][mask]
                        rows.append(
                            dict(
                                split=s,
                                age=a,
                                scope=group,
                                model=model,
                                ref=ref,
                                task=task,
                                n=len(v),
                                score=v.mean(),
                                base=old.mean(),
                                **stat(old - v),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "andalusiteaudio.csv", index=False, float_format="%.10f")
    print(
        out.query("age==0 and scope=='all' and model=='exact' and ref=='coarse' and task=='hit'").to_string(index=False)
    )


if __name__ == "__main__":
    main()
