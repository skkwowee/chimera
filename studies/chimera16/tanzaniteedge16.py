"""Tanzanite. First shooter and first opponent harmed in development.

Primary is receiving side summed 26-class Brier versus direct. Equal
victim shares for ties. Given is a diagnostic among observed contacts.
"""

import numpy as np
import pandas as pd
from tanzanitepair16 import RAYS, TEST, path
from tanzanitescore16 import OUT, SPLIT, brier, data, masks, read, stats


def sample():
    z = data()
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"], z["tick"])
        np.testing.assert_array_equal(f["r"], z["r"])
        z["weights"] = f["weights"].astype(float)
    return z


def loss(z, a, h, direct=False):
    y = z["label"][:, h].astype(float)
    flat = z["weights"][:, h].reshape(len(y), 25)
    q = a[:, h]
    hit = q[:, :, 12:17] if direct else q[:, :, 7:12]
    p = hit.reshape(len(y), 25)
    cond = p / p.sum(1, keepdims=True).clip(1.0e-9)
    out = dict(
        pair=brier(flat, p),
        shooter=brier(y[:, :, 1], hit.sum(2)),
        victim=brier(z["weights"][:, h].sum(1), hit.sum(1)),
        event=(flat.sum(1) - p.sum(1)) ** 2,
        given=np.square(flat - cond).sum(1),
    )
    if not direct:
        out.update(
            fire=brier(y[:, :, 0], q[:, :, 0]),
            clean=brier(y[:, :, 3], q[:, :, 3]),
            late=brier(y[:, :, 4], q[:, :, 4]),
            clean_pair=brier(
                (z["weights"][:, h] * y[:, :, 3, None]).reshape(len(y), 25), q[:, :, 17:].reshape(len(y), 25)
            ),
        )
    return out


def main():
    z = sample()
    rows = []
    masks0 = masks(z)
    for s in SPLIT:
        a = read(z, s, "sweep", path)
        for h in range(2):
            primary = loss(z, a, h)
            refs = dict(direct=loss(z, a, h, True))
            for k in TEST if s == "strict" else ("single",):
                refs[k] = loss(z, read(z, s, k, path), h)
            for key, v in refs.items():
                for scope in ("all", "first"):
                    mask = masks0[scope]
                    for task, b in v.items():
                        ix = mask if task != "given" else mask & z["label"][:, h, :, 1].any(1)
                        u, w = primary[task][ix], b[ix]
                        rows.append(
                            dict(
                                split=s,
                                side=h,
                                scope=scope,
                                task=task,
                                ref=key,
                                n=len(u),
                                score=u.mean(),
                                base=w.mean(),
                                gain=(w - u).mean(),
                                **stats(z["frame"][ix], w - u),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tanzaniteedge.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and side==0 and task=='pair' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
