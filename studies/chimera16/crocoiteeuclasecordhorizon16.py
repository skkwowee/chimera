"""Longer tactical labels and spectator features frozen 500 ms after a gun kill."""

import numpy as np
from crocoiteeuclasearcbranch16 import G, V
from crocoiteeuclasebowprice16 import resources, rotate, spread, truth
from crocoiteeuclasebowrole16 import roles
from crocoiteeuclasecordshare16 import OUT, load, path, prior, store
from crocoiteeuclasequilldata16 import events
from crocoiteeuclasezenithnet16 import store as zen

H = (128, 224, 352, 672)


def targets(b, z, keep):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, p, w, gun, kind, _ = f["events"].T
    ok = (kind == 1) & (gun == 1) & (p >= 0) & (w >= 0) & (w // 5 != p // 5)
    ix = b["s"]
    clock = (100 * z["r"][ix, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][ix, None]
    keys = np.r_[np.sort((100 * r[ok].astype(np.int64) + w[ok]) * 10**7 + t[ok]), 10**18]
    lag = keys[np.searchsorted(keys, clock + 32, "right")] - clock
    out = []
    for h in H:
        hit = (lag <= np.minimum(h, z["remaining"][ix])[:, None]) & b["alive"]
        if h == 128:
            np.testing.assert_array_equal(hit[keep], b["y"].any(2)[keep])
        out.append(hit[:, 5:].sum(1) - hit[:, :5].sum(1))
        print(h, hit[keep].sum())
    return np.column_stack(out)


def main():
    b, z, _, _ = load()
    label, _, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    with np.load(prior("data")) as f:
        d = dict(f)
    with np.load(zen("ray")) as f:
        ray = dict(f)
    s = b["s"]
    x = z["x"][s, np.where(z["off"] == 32)[0].item()]
    live = b["alive"]
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    rot = rotate(live)
    idx = np.arange(len(s))[:, None]
    ally = (np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool)
    dist = np.linalg.norm(x[:, None, :, :3] - x[:, :, None, :3], axis=3)
    proximity = np.exp(-dist / 700) * live[:, None, :]
    support = (proximity * ally).max(2)
    mask = d["mask"]
    _, total = resources(b, z, 32)
    role, team = roles(b)

    def pool(q):
        a = q * mask
        t = a[:, G < 5]
        c = a[:, G >= 5]
        return np.c_[t.max(1) - c.max(1), t.sum(1) - c.sum(1)]

    clear = d["32_range"][:, :, 2]
    smoke = d["32_range"][:, :, 4]
    strength = ray["32_now"][:, :, 0]
    w = d["32_slots"][:, :, 24]
    projected = ray["32_forward"][:, :, 0]
    held = d["16_range"][:, :, 2]
    gain = (strength - ray["16_now"][:, :, 0]).clip(0)
    move = d["32_motion"]
    near = d["32_range"][:, :, 0]
    aim = w * strength
    turn = move[:, :, 0]
    cross = d["32_cover"]
    speed = ray["32_speed"][:, :, 0]
    seen = aim * clear
    opened = clear * (1 - held)
    fields = [
        clear,
        smoke,
        aim,
        seen,
        aim * smoke,
        projected,
        turn,
        opened,
        gain * clear,
        seen * support[:, G],
        seen * speed,
        seen * cross[:, :, 1],
        seen * cross[:, :, 0],
        seen * (1 - x[:, V, 5] / 100),
        near * move[:, :, 2],
        strength * role[:, V, 0],
    ]
    out = dict(
        net=targets(b, z, keep),
        keep=keep,
        state=np.c_[b["state"], spread(), total, team],
        geometry=np.hstack([pool(q) for q in fields]),
    )
    for name, start in (("early", 0), ("recent", 16), ("wrong", 0), ("prior", -16)):
        blocks = []
        for kind in ("step", "shot", "give", "take"):
            a = (count(kind, start, start + 16) > 0).astype(float)
            if name == "wrong":
                a = a[idx, rot]
            src = a[:, V]
            own = a[:, G]
            # Associate a source with each potential observer. These features do not imply audibility.
            blocks.extend(
                [
                    pool(src * near),
                    pool(src * near * turn),
                    pool(src * gain * w),
                    pool(src * projected),
                    pool(own * aim),
                    pool(own * seen * support[:, G]),
                ]
            )
        out[name] = np.hstack(blocks)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(store("horizon"), **out)


if __name__ == "__main__":
    main()
