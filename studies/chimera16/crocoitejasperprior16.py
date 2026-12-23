"""Hold the Zircon combat forecasts fixed across all objective prices."""

import numpy as np
from crocoitejasperroute16 import FILE as ROUTE
from crocoitejasperroute16 import ROOT
from crocoitezirconroster16 import BITS, LAW, assign, doubles, fuse
from crocoitezirconscore16 import FIELD, NET, PEEK, TABLE, decode, forecast, price, project, sample
from crocoitezirconscore16 import FILE as SECOND

FILE = ROOT / "crocoitejasperprior-path-local.npz"


def main():
    z = sample()
    with (
        np.load(ROUTE) as f,
        np.load(FIELD) as field,
        np.load(NET) as net,
        np.load(PEEK) as peek,
        np.load(SECOND) as b,
        np.load(TABLE) as bank,
        np.load(LAW) as model,
    ):
        s = f["s"]
        ix = f["ix"]
        for h in (bank["s"][ix], b["s"], model["s"]):
            np.testing.assert_array_equal(s, h)
        live = f["live"]
        out = dict(s=s)
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, make = forecast(z, b, field, net, peek, split)
            edge, _, raw = decode(v, i, e, mass, group, make("full"))
            path = project(raw, b["feed"])["path"]
            out[split + "_win"] = price(bank[split][ix], path, f["illegal"])
            law = model[split + "_fresh"].astype(float)
            law[live.sum(1)[:, None] == BITS.sum(1)] = 0
            law /= law.sum(1, keepdims=True)
            single = assign(fuse(law, path, b["feed"], f["illegal"]), raw, live, "single")
            roster = doubles(edge, i, e, live, single)
            out[split + "_risk"] = roster @ BITS
            out[split + "_mask"] = roster.astype("f")
            prob = path * (~f["illegal"])
            out[split] = prob / prob.sum(1, keepdims=True)
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
