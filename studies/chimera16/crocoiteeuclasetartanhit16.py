"""As-of damage context and future outgoing and incoming damage clocks. Future marks for training and scoring only."""

import numpy as np
from crocoiteeuclaseloomlabel16 import events
from crocoiteeuclasetartanfit16 import pairs, pop, read, store, weave


def main():
    a = read("data", weave)
    f = read("field", pop)
    i, u, v = a["i"], a["u"], a["v"]
    rr, t, actor, victim, gun, kind, hp = events()
    ok = (
        (kind == 0)
        & (hp > 0)
        & (actor >= 0)
        & (actor < 10)
        & (victim >= 0)
        & (victim < 10)
        & (actor // 5 != victim // 5)
    )

    def key(r, p, q, t):
        return (100 * r.astype(np.int64) + p * 10 + q) * 10**7 + t

    now = key(a["r"][i], u, v, a["tick"][i])
    out = {}
    for tag, mask in [("all", ok), ("gun", ok & (gun == 1))]:
        bank = key(rr[mask], actor[mask], victim[mask], t[mask])
        order = np.argsort(bank)
        bank = bank[order]
        prefix = np.r_[0, hp[mask][order].cumsum()]
        end = np.searchsorted(bank, now, "right")
        dt = (np.r_[bank, 10**17][end] - now).clip(max=9999)
        assert dt.min() > 0
        out[tag] = dt
        out[tag + "past"] = np.column_stack(
            [
                (prefix[end] - prefix[np.searchsorted(bank, now - width, "right")]).clip(max=100) / 100
                for width in [8, 32, 128]
            ]
        )
        if tag == "all":
            sent = np.full(len(f["h"]), 9999)
            np.minimum.at(sent, f["sender"], dt)
            np.testing.assert_array_equal(sent, f["sent"])
    e, rev, yes, y = pairs(a)
    for tag in ["all", "gun"]:
        dt = out[tag]
        left, right = dt[e], dt[rev]
        core = a["i"][e] < int(a["size"])
        valid = core & yes
        hit = (left != right) & (np.minimum(left, right) <= a["dt"][a["i"][e]])
        print(
            tag,
            valid.sum(),
            sum(valid & hit),
            sum(valid & hit & ((left < right) == y)),
            sum(core & (np.minimum(left, right) <= 128) & (left != right)),
        )
    np.savez(store("hit"), **out)


if __name__ == "__main__":
    main()
