"""Causal lookup by already-observed gun deaths. Heading proxies do not establish sight."""

import numpy as np
from crocoiteeuclasedriftslot16 import ledger, rotate
from crocoiteeuclasehingeduel16 import G, R, T, V, data, load, store


def lookup(b, z):
    base = z["r"].astype(np.int64) * 10**7 + z["t"]
    read = base[b["s"]] + 224
    offsets = z["off"]
    candidates = np.flatnonzero(offsets >= 0)
    keys = base[:, None] + offsets[candidates]
    order = np.argsort(keys.ravel(), kind="stable")
    found = order[np.searchsorted(keys.ravel()[order], read, "right") - 1]
    a, h = np.unravel_index(found, keys.shape)
    lag = read - keys[a, h]
    assert np.array_equal(z["r"][a], z["r"][b["s"]])
    assert lag.min() >= 0 and lag.max() <= 192
    return a, candidates[h], lag


def main():
    b, z, _, _ = load()
    f = data()
    a, h, age = lookup(b, z)
    print("refreshed", ((age < f["age"]) & f["keep"]).sum())
    x = z["x"][a, h].astype(float)
    older = np.searchsorted(z["off"], z["off"][h] - 8)
    np.testing.assert_array_equal(z["off"][older], z["off"][h] - 8)
    old = z["x"][a, older].astype(float)
    count = ledger(b, z)
    past = 224 - age[:, None]
    alive = f["mask"].reshape(len(a), 10, 5).any(2)
    hp = (x[:, :, 5] - count("hurt", past, 224)).clip(0, 100) / 100
    print("hp differences", ((hp[:, G] - f["state"][:, :, 4] > 1e-4) & f["mask"]).sum())
    perm = rotate(alive)
    ix = np.arange(len(a))[:, None]
    decay = np.exp(-age[:, None] / 64)

    def eye(q):
        p = q[:, :, :3].copy()
        p[:, :, 2] += 64 - 18 * q[:, :, 11]
        return p

    pos = eye(x)
    speed = ((pos - eye(old)) ** 2).sum(2) ** 0.5 / 32
    dz = pos[:, V] - pos[:, G]
    dist = np.linalg.norm(dz, axis=2).clip(1)
    near = np.exp(-dist / 800)

    def lock(q):
        yaw, pitch = np.deg2rad(q[:, :, 3:5]).transpose(2, 0, 1)
        axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)

        def measure(h):
            cosine = (h * dz).sum(2) / dist
            return np.arccos(np.clip(cosine, -1, 1))

        return measure(axis[:, G]), measure(axis[ix, perm][:, G])

    angle, fake = lock(x)
    previous, _ = lock(old)
    focus = np.exp(-angle * 7)
    swing = focus - np.exp(-previous * 7)
    clean = (x[:, :, 9] == 0) & (x[:, :, 8] > 0)
    gun = clean[:, G]
    shot = count("shot", past - 24, past - 8) > 0
    step = count("step", past - 24, past - 8) > 0
    # Cues precede the measured change in heading, with distance as a soft proxy.
    sound = np.stack([step[:, V] * near, shot[:, V] * np.sqrt(near)], 2)

    def difference(q):
        return q[:, T] - q[:, R]

    def slot(q):
        return difference(q[:, G])

    features = {}
    features["kit"] = np.dstack(
        [slot(x[:, :, 7] / 4500), slot(x[:, :, 6] / 100), slot(hp), slot(np.sqrt(hp)), slot((hp < 0.37) * 1.0)]
    )
    features["gun"] = np.dstack(
        [
            slot(v * decay)
            for v in [
                clean,
                x[:, :, 9],
                x[:, :, 10],
                x[:, :, 11],
                speed.clip(0, 2),
                x[:, :, 8].clip(0, 30) / 30,
                x[:, :, 14].clip(0, 2) / 2,
            ]
        ]
    )

    def aim(v):
        return difference(
            np.dstack([np.exp(-v * 2), np.exp(-v * 10), np.exp(-v * 30), np.exp(-v * 10) * gun, (v < 0.05) * near])
            * decay[:, :, None]
        )

    features["aim"] = aim(angle)
    features["wrong"] = aim(fake)
    features["old"] = aim(previous)
    features["turn"] = difference(np.dstack([swing, swing.clip(0), swing * gun, focus * near]) * decay[:, :, None])
    for key, cue in (
        ("cue", sound),
        (
            "reverse",
            np.stack([(count(tag, past - 8, past) > 0)[:, V] * near**e for tag, e in (("step", 1), ("shot", 0.5))], 2),
        ),
    ):
        features[key] = difference(
            np.concatenate([cue, cue * swing[:, :, None], cue * focus[:, :, None]], 2) * decay[:, :, None]
        )
    mark = focus * alive[:, G] * gun
    crowd = mark.reshape(len(a), 10, 5).sum(2)[:, V] - mark
    others = (
        alive[:, None, :]
        * np.exp(-np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3) / 600)
        * (np.arange(10)[:, None] // 5 == np.arange(10) // 5)
        * ~np.eye(10, dtype=bool)
    ).max(2)
    features["help"] = difference(
        np.dstack([crowd, crowd * focus, others[:, G], others[:, G] * focus]) * decay[:, :, None]
    )
    features["age"] = age
    assert all(np.isfinite(v).all() for v in features.values())
    np.savez(store("field"), **features)


if __name__ == "__main__":
    main()
