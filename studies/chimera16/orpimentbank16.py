"""Orpiment. Plant versus elimination after a fresh wound.

Hemimorphite's 7,201 development readings +16 ticks after the hit.
Score through 20 seconds from the reading, inclusive. A plant takes
precedence over the end of its round. Without a recorded plant use
the actual round end. Separate a CT win with T still alive from
elimination using death events up to that end. All future information
is confined to labels. C4 and inventory sampled at impact. Routes use
the current and preceding quarter second, plus fixed projections.
Hypothetical survival weights remove one further living non-duelist
uniformly per affected team. Time and identity are spectator features.
"""

import numpy as np
from hemimorphitebase16 import FILE as PRICES
from hemimorphitefire16 import FILE as DIRECT
from hemimorphiteroute16 import ANGLE, OUT, load, norm, prepare
from hemimorphiteroute16 import FILE as REF
from hemimorphiteroute16 import read as previous
from hemimorphitevalue16 import branches, force
from scoroditebank16 import read as context
from scoroditevalue16 import degrees, sight

FILE = OUT / "orpimentbank-clock-local.npz"
SPLIT = ("strict", "teams", "maps")
BINS = (128, 320, 640, 1280)
EVENT = ("plant", "T_end", "CT_elimination", "CT_other", "open")


def read():
    with np.load(FILE) as f:
        return dict(f)


def outcomes(o):
    tick = o["tick"] + 16
    last = o["remaining"] - 16
    lead = o["plant"] - tick
    assert (lead > 0).all() and (last > 0).all()
    ts = np.where(o["j"] < 5, o["win"], ~o["win"].astype(bool)).astype(bool)
    e = np.load(OUT / "popfire-local.npz")["events"]
    dead = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    key = dead[:, 0] * 10 + dead[:, 3]
    assert len(np.unique(key)) == len(key)
    order = np.argsort(key)
    want = o["r"][:, None] * 10 + np.arange(10)
    idx = order[np.searchsorted(key[order], want).clip(max=len(key) - 1)]
    loss = np.where(key[idx] == want, dead[idx, 1] - tick[:, None], 999999)
    wipe = np.where(o["live"], loss, 0).reshape(len(tick), 2, 5).max(2)
    planted = np.isfinite(lead)
    assert not (planted & (lead > last)).any()
    ct_elim = wipe[:, 0] <= last
    t_elim = wipe[:, 1] <= last
    clock = np.where(planted, lead, last).astype(int)
    case = np.select([clock > BINS[-1], planted, ts, ct_elim], [4, 0, 1, 2], 3)
    assert not ((case == 1) & ~ts).any() and not (np.isin(case, [2, 3]) & ts).any()
    print("cases", np.bincount(case), "T end with CT alive", ((case == 1) & ~t_elim).sum(), flush=True)
    return dict(case=case, clock=clock, last=last, plant=lead, win=ts, wipe=wipe)


def main():
    z = previous()
    h = z["age"] == 16
    _, o, basic, extra, truth, valid, dist = prepare(z, h)
    _, remain, _, _ = branches(o)
    _, support = force(o, remain)
    result = outcomes(o)
    x = o["cur"]
    live = o["live"]
    raw = context()
    for k in ("r", "tick", "idx", "age"):
        np.testing.assert_array_equal(raw[k], z[k])
    order = np.argsort(raw["order"][h].reshape(len(x), 10), axis=1)
    signals = raw["sound"][h].reshape(len(x), 10, -1)[np.arange(len(x))[:, None], order]
    # Two channels, each with three 125ms report bins and five fields.
    reports = signals.reshape(len(x), 10, 2, 3, 5)
    public = dict(
        cur=x,
        old=o["now"],
        kit=o["kit"],
        time=o["frame"].seconds.to_numpy(),
        tick=o["tick"] + 16,
        remain=remain,
        support=support,
        dist=dist,
        live=live,
        truth=truth,
        valid=valid,
        reports=reports,
        seen=sight(o),
        aim=degrees(x),
        shots=o["n16"],
        since=o["age16"],
        budget=z["budget"][h],
        basic=basic,
        access=extra["forward"],
        **{k: o[k] for k in ["r", "i", "j", "dmg", "pair"]},
    )
    for split in SPLIT:
        g = load(z, ANGLE, split)["union"][h]
        gpu = norm(load(z, DIRECT, split)["single"][h, 4:])
        cpu = load(z, PRICES, split)["pair"][h]
        joint = 0.5 * (gpu + cpu)[:, :, None] * norm(g)
        law = joint.transpose(0, 2, 1).reshape(-1, 16)
        np.testing.assert_allclose(law.sum(1), 1)
        assert not law[~valid].any()
        public[split] = law
    with np.load(REF) as f:
        for k in ("r", "tick", "truth"):
            np.testing.assert_array_equal(public[k], f[k])
        np.testing.assert_array_equal(f["actual"], result["case"] == 0)
        np.testing.assert_allclose(public["strict"], f["law"].transpose(0, 2, 1).reshape(-1, 16))
        public["baseline"] = np.c_[f["plant"], np.where(o["j"] < 5, f["win"], 1 - f["win"])]
    print("ages", np.quantile(public["time"], [0, 0.25, 0.5, 0.75, 1]), flush=True)
    np.savez_compressed(FILE, **public, **result)


if __name__ == "__main__":
    main()
