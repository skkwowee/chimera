"""For each projected incoming exposure compare the earliest defender
and third-party response with exact subsequent gun contacts."""

import numpy as np
from crocoiteeuclaseexitgrid16 import OUT
from crocoiteeuclasefirenet16 import GRID, sample
from crocoiteeuclasepeelcover16 import KIT, ROOT, network, state

FILE = ROOT / "crocoiteeuclasepeelpairs-local.npz"


def main():
    z = sample()
    with np.load(GRID) as a, np.load(KIT) as b, np.load(OUT / "popfire-local.npz") as f:
        s, q, t, u, v = a["s"], a["q"], a["t"], a["u"], a["v"]
        live = b["x"][:, 1, :, 10] > 0
        sight, focus, _ = network(a, b)
        _, role, loaded, wait, ready, recoil, penalty, shots, age, speed = state(b, 1)
        rnd, tick, src, dst, gun, kind, hp = f["events"].T
        ix, h = np.where(a["live"])
        assert np.all(live[t[ix], u[ix]])
        keep = sight[t[ix], v[ix, h], u[ix]].any(1)
        ix, h = ix[keep], h[keep]
        r = t[ix]
        victim = u[ix]
        threat = v[ix, h]
        allies = 5 * (victim[:, None] // 5) + np.arange(5)
        aid = live[r[:, None], allies] & (allies != victim[:, None])
        clock = 100 * z["r"][s[q[ix]]].astype(np.int64) * 10**7 + b["tick"][r]
        legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        out = dict(ix=ix, h=h, r=r, q=q[ix], s=s, j=a["j"][ix], actor=victim, rival=threat, mate=allies, aid=aid)
        for tag, sel in (("hit", ((kind == 0) & (hp > 0)) | (kind == 1)), ("kill", kind == 1)):
            take = legal & sel
            seq = np.sort((rnd[take].astype(np.int64) * 100 + 10 * src[take] + dst[take]) * 10**7 + tick[take])

            def lag(i, k, seq=seq):
                ref = clock[:, None] + (10 * i + k) * 10**7
                return (np.r_[seq, 10**18][np.searchsorted(seq, ref, "right")] - ref).clip(max=256)

            out[tag + "_ally"] = np.where(aid, lag(allies, threat[:, None]), 256)
            out[tag + "_self"] = lag(victim[:, None], threat[:, None])[:, 0]
            out[tag + "_enemy"] = lag(threat[:, None], victim[:, None])[:, 0]
        np.testing.assert_array_equal(out["kill_enemy"] <= 64, a["pair"][ix, h, 7])
        np.testing.assert_array_equal(out["kill_self"] <= 64, a["pair"][ix, h, 6])
        out["incoming"] = sight[r, threat, victim]
        out["returning"] = sight[r, victim, threat]
        out["incoming_focus"] = focus[r, threat, victim]
        out["return_focus"] = focus[r, victim, threat]
        out["support"] = sight[r[:, None], allies, threat[:, None]] * aid[:, :, None]
        out["focus"] = focus[r[:, None], allies, threat[:, None]] * aid[:, :, None]
        out["actor_y"] = a["y"][ix]
        for k, m in dict(role=role, loaded=loaded, wait=wait, ready=ready, recoil=recoil, speed=speed).items():
            out[k] = m[r, victim]
            out[k + "_enemy"] = m[r, threat]
            out[k + "_ally"] = m[r[:, None], allies]
        print(len(ix), out["support"].any((1, 2)).sum(), (out["hit_ally"].min(1) <= 64).sum())
        np.savez(FILE, **out)


if __name__ == "__main__":
    main()
