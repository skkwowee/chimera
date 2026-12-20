"""Check whether an advance warning describes the same shooter at both events.
Use future event identity only to grade already frozen spectator predictions.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapwarning-{split}-local.npz")
        r = z["r"]
        frame = d.iloc[r]
        rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        fire = np.load(OUT / "nextfire-local.npy")[r]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        shot = np.where(fire > 0, fire, 193)
        hit = np.where(gun > 0, gun, 193).min(2)
        first = shot.min(1)
        damage = hit.min(1)
        valid = (first >= 32) & (first <= damage) & (damage <= 192)
        assert len(r) == 8854 and valid.sum() == 1091
        a, b = shot == first[:, None], hit == damage[:, None]
        unique = (a.sum(1) == 1) & (b.sum(1) == 1)
        same = (a & b).any(1)
        side = (a.argmax(1) // 5) == (b.argmax(1) // 5)
        for model in ("multi_state", "multi_forward", "competing"):
            p = z[model]
            for threshold in (0.2, 0.3, 0.4):
                ix = choose(rd, frame.seconds.to_numpy(), p >= threshold)
                good = ix[valid[ix]]
                strict = good[unique[good]]
                match = strict[same[strict]]
                if model == "multi_state" and threshold == 0.3 and split == "maps":
                    assert len(ix) == 502 and len(good) == 211
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        threshold=threshold,
                        calls=len(ix),
                        timely=len(good),
                        ties=len(good) - len(strict),
                        same=len(match),
                        teammate=int((~same[strict] & side[strict]).sum()),
                        opponent=int((~side[strict]).sum()),
                        precision=len(match) / len(ix),
                        lead_s=np.median(first[match]) / 64,
                        immediate=(damage[match] == first[match]).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    assert (df.timely == df.ties + df.same + df.teammate + df.opponent).all()
    df.to_csv(OUT / "gapidentity.csv", index=False)
    print(df.query("threshold==.3").to_string(index=False))


if __name__ == "__main__":
    main()
