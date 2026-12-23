"""Swap conditional casualty identity while preserving count and trade forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuritejoint16 import FILE
from crocoiteeuclaseberylgatedecompose16 import decompose
from crocoiteeuclaseberylgatejoint16 import rotate
from crocoiteeuclaseonyxedgeprice16 import (
    OUT,
    PRICE,
    SPLITS,
    compile_process,
    forecasts,
    graph,
    load,
    partition,
    score,
    values,
)


def cells_of(a, key, call, detail, roster, parts):
    x, p = partition(a, key, call, roster, parts)
    v, q = next(pair for method, pair in forecasts(x, p) if method == "mix")
    cells = np.zeros((len(v), 6, 36, 11))
    status = detail(len(v), 4, np.ascontiguousarray(a[key + "_rate"].transpose(0, 3, 1, 2), dtype=float), roster, cells)
    assert status == 0
    np.testing.assert_allclose(cells[:, :, :, 0], x[:, :, :36], atol=1e-9)
    m = x[:, 2:, :36].sum(2)
    cells[:, 2:] *= np.divide(q, m, out=np.ones_like(m), where=m > 0)[:, :, None, None]
    np.testing.assert_allclose(cells[:, :, :, 1:].sum((1, 2)), v[:, 36:], atol=1e-8)
    return cells


def assign(base, donor):
    a = base[:, :, :, 0]
    b = donor[:, :, :, 0]
    # Fall back to the original cell if the donor has no support.
    ratio = np.divide(a, b, out=np.zeros_like(b), where=b > 0)
    death = np.einsum("nki,nkij->nj", ratio, donor[:, :, :, 1:])
    death += np.einsum("nki,nkij->nj", b == 0, base[:, :, :, 1:])
    own = base[:, :, :, 1:].sum((1, 2))
    np.testing.assert_allclose(death.reshape(-1, 2, 5).sum(2), own.reshape(-1, 2, 5).sum(2), atol=1e-7)
    return death


def evaluate(file, modes, ref, suffix, reference=FILE):
    b, z, d, plan = load()
    call = compile_process()
    detail = compile_process(by_count=True)
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    death = b["y"].any(2)
    n = np.arange(len(death))
    perm = rotate(b["alive"])
    rows = []
    with np.load(file) as a, np.load(reference) as old, np.load(PRICE) as f:
        for split in SPLITS:
            val = {}
            table = f[split + "_count_price"]

            def record(name, pm, x, val=val, table=table):
                assert (x >= -1e-7).all() and (x <= b["alive"] + 1e-7).all()
                v = values(b, np.c_[pm, x], table)
                err = x - death
                log = -(death * np.log(x.clip(1e-10)) + (~death) * np.log((1 - x).clip(1e-10))).sum(1)
                val[name] = np.c_[v[:, 0], v[:, 2], decompose(err)[:, 1], log, err[n, b["killer"]] ** 2, v[:, 3]]

            base = cells_of(old, split + "_" + ref, call, detail, roster, parts)
            pm = base[:, :, :, 0].sum(1)
            own = assign(base, base)
            record(ref, pm, own)
            for mode in modes:
                donor = cells_of(a, split + "_" + mode, call, detail, roster, parts)
                target = assign(base, donor)
                record(mode, donor[:, :, :, 0].sum(1), assign(donor, donor))
                record(mode + "swap", pm, target)
                record(mode + "half", pm, (target + own) * 0.5)
                record(mode + "rotate", pm, target[n[:, None], perm])
                np.testing.assert_allclose(val[ref][:, [0, 5]], val[mode + "swap"][:, [0, 5]], atol=1e-7)
            score(
                rows,
                d,
                {"all": plan["all"]},
                split,
                "transfer",
                val,
                ["win", "dead", "within", "player_log", "killer", "margin"],
                ref,
            )
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasezincite" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, ["forward", "reverse", "target", "observer"], "pad", "transfer")
