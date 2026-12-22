"""Sapphire. On the same replay cases compare the ordered pair to simple rules.

Take the trailing side and predict the exact lead-erasing gun kill.
Nearest chooses the shortest 3D distance. Aim chooses best shooter
alignment among estimated visible lines, then distance. Motion
uses best projected visible aim and readiness over one second, then
distance. Also predict independently within those same sides from
marginals of the pair table. Compare correct names per call with no
future selection. The late and clean columns count joint successes
including the timing condition, on the original denominator.
"""

import numpy as np
import pandas as pd
from dahliabank16 import REV, K, V
from rubybank16 import BANK
from sapphirescore16 import OUT, SPLITS, bootstrap, development, first, load, panels, read, targets, unpack


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    with np.load(BANK) as f:
        rays = f["edges"]
        np.testing.assert_array_equal(f["kills"], z["kills"])
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    shots = ev[(ev[:, 5] == 2) & (ev[:, 4] > 0)]
    out = []
    for s in SPLITS:
        i, q, _ = read(z, s, "relay")
        g = panels(z, t, i)["ahead"]
        j = i[g]
        r = z["r"][j]
        tick = z["tick"][j]
        lo, hi = np.searchsorted(shots[:, 0], [r, r + 1])
        earliest = np.array(
            [
                min((v - clock for v in shots[l:h, 1] if v > clock), default=999)
                for l, h, clock in zip(lo, hi, tick, strict=True)
            ]
        )
        allowed = (z["i"][j, None] // 5 == V // 5) & z["live"][j][:, V] & z["live"][j][:, K]
        x = z["x"][j, 1, :, :3]
        gap = np.linalg.norm(x[:, V] - x[:, K], axis=2)

        def choose(field, mask=allowed, distance=gap):
            idx = np.lexsort((distance, -field, ~mask))[:, 0]
            assert mask[np.arange(len(idx)), idx].all()
            return idx

        now = rays[j][:, REV][:, :, 0, 2]
        motion = rays[j][:, REV][:, :, :5, 1].max(2)
        actual = t["victim"][j] * 5 + t["source"][j] % 5
        actual[t["source"][j] == 10] = -1
        late = t["lag"][j] >= 64
        for start, rule, cut in ((0, "any", 0.52), (1, "later", 0.23), (2, "quiet", 0.018)):
            p = unpack(q[g])[:, start:, :, :5].sum((1, 4)).reshape(len(g), 50) * allowed
            table = p.reshape(-1, 2, 5, 5)
            independent = (table.sum(3, keepdims=True) * table.sum(2, keepdims=True)).reshape(-1, 50)
            pick = p.argmax(1)
            models = dict(near=choose(-gap), aim=choose(now), motion=choose(motion), separate=choose(independent))
            peak = p.max(1)

            def subset(cut, prob=peak, r=r, tick=tick):
                ids = np.flatnonzero(prob >= cut)
                return ids[first(r[ids], tick[ids], prob[ids])]

            for scope, idx in dict(all=np.arange(len(g)), first=subset(0), card=subset(cut)).items():
                stat = bootstrap(d, r[idx])
                for label, accept in dict(pair=np.ones_like(late), late=late, clean=late & (earliest >= 64)).items():
                    yes = ((pick == actual) & accept)[idx]
                    for name, pred in models.items():
                        compare = ((pred == actual) & accept)[idx]
                        out.append(
                            dict(
                                split=s,
                                scope=scope,
                                rule=rule,
                                label=label,
                                ref=name,
                                n=len(idx),
                                hits=yes.sum(),
                                base=compare.sum(),
                                different=(pred[idx] != pick[idx]).sum(),
                                **stat(yes.astype(float) - compare),
                            )
                        )
    df = pd.DataFrame(out)
    print(df.query("split=='strict' and scope=='card' and label=='late' and rule=='later'").to_string(index=False))
    df.to_csv(OUT / "sapphirerank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
