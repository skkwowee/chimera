"""Hedenbergite. Audit 16-tick firing histories at the 250 ms pause.

Miss means at least one reported gun discharge and no opposing
gun injury or kill from this actor in the same 16 ticks. These
can include sprays, utility denial and deliberate covers. Choose
a reference opponent by alignment to clear probes plus
one fifth the alignment to the player center at the pause, and separately at the prior reading.
Do not use the future recipient to select the opponent. Exclude
dead actors. Score per live slot, with the first eligible slot of
the first qualifying reading per round as a sensitivity check.
Development spectator forecasts only.
"""

import numpy as np
import pandas as pd
from arfvedsonitescore16 import FILE as CHAIN
from arfvedsonitescore16 import FULL, assess_one, models
from hedenbergitemodel16 import FILE, MAIN, OUT, TEST, bank, development, history, local, read, records


def problem(z, m):
    b = bank(z)

    def sides(v, i):
        return np.concatenate([v[..., i], v[..., i + 26].transpose(0, 2, 1)], 1)

    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    live = mask.any(2)
    line = sides(b["base"], 29)
    face = sides(b["base"], 19)
    ref = np.where(mask, line + 0.2 * face, -1).argmax(2)
    fixed = ref[z["anchor"]]
    now = sides(b["base"], 27).max(2) > 0
    slots = local(z)
    killer = slots == z["killer"][:, None]
    last, prev, harm, count = history(z)
    miss = live & (last < 16) & (harm >= 16)
    assert np.array_equal(count > 0, last < 16)
    assert not (miss & (count == 0)).any()
    masks = dict(
        live=live,
        miss=miss,
        single=miss & (count == 1),
        burst=miss & (count >= 2),
        line=miss & now,
        hidden=miss & ~now,
        killer=miss & killer,
        other=miss & ~killer,
        rival=miss & (slots // 5 != z["killer"][:, None] // 5),
        changed=miss & (ref != fixed),
        hit=live & (last < 16) & (harm < 16),
        quiet=live & (last >= 16),
    )
    return ref[m], fixed[m], {k: v[m] for k, v in masks.items()}


def pack(q):
    return np.concatenate([q.sum(3), q.sum(2), q[:, :, :2].sum(2)], 2)


def terms(q, ref, fixed):
    time = q[:, :, :6]
    fate = q[:, :, 6:22]
    dmg = fate[:, :, :15].reshape(-1, 10, 5, 3)
    early = q[:, :, 22:37].reshape(-1, 10, 5, 3)
    target = dmg.sum(3)
    ix = (np.arange(len(q))[:, None], np.arange(10))
    hit = target.sum(2)
    same = target[ix + (fixed,)]
    return dict(
        time=time,
        fast=time[:, :, :2].sum(2),
        retry=1 - time[:, :, 5],
        hit=hit,
        early=early.sum((2, 3)),
        fate=fate,
        target=target,
        aim=target[ix + (ref,)],
        same=same,
        different=hit - same,
        finish=dmg[:, :, :, 1:].sum((2, 3)),
        reply=dmg[:, :, :, 2].sum(2),
    )


def predictions(z, m, s):
    raw = models(FILE, z, m, s)
    assert set(raw) == set(MAIN + (TEST if s == "strict" else ()))
    old = models(CHAIN, z, m, s)
    raw.update({k: pack(old[k]) for k in ("chain", "flat")})
    return raw


def main():
    z = read()
    m = z["dt"] == 16
    np.testing.assert_array_equal(z["tick"][m] - z["tick"][z["anchor"][m]], 16)
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    ref, fixed, masks = problem(z, m)
    actual = terms(pack(records(z)[0][m]), ref, fixed)
    for k, h in masks.items():
        print(
            k,
            h.sum(),
            len(np.unique(z["r"][m][h.any(1)])),
            {a: round(float(v[h].sum()), 2) for a, v in actual.items() if v.ndim == 2},
            flush=True,
        )
    rows = []
    for s in ("strict", "teams", "maps"):
        pred = {k: terms(q.astype(float), ref, fixed) for k, q in predictions(z, m, s).items()}
        edge = models(FULL, z, m, s)["edge"]
        for tag, h in masks.items():
            if tag not in ("live", "miss") and s != "strict":
                continue
            i, j = np.where(h)
            here = dict(r=z["r"][m][i])
            frame = fr.iloc[i].reset_index(drop=True)
            keep = np.ones(len(i), bool)
            for task, truth in actual.items():
                if tag not in ("live", "miss") and task not in ("time", "fast", "hit", "retry"):
                    continue
                q = {k: v[task][i, j] for k, v in pred.items()}
                if task == "fast":
                    q.update(edge=edge[i, j])
                assess_one(rows, here, frame, s, keep, tag, task, truth[i, j], q, "countdown")
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "hedenbergitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
