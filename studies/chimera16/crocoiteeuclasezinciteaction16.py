"""Motion and sensory history, plus separate censor-aware future labels."""

import numpy as np
from crocoiteeuclaseazuriteray16 import FILE as RAY
from crocoiteeuclaseopalscore16 import OUT, load
from crocoiteeuclasezinciteclean16 import FILE as OTHER
from crocoitefeednet16 import degrees, events

FILE = OUT / "crocoiteeuclasezinciteaction-local.npz"


def main():
    b, z, d, plan = load()
    s = b["s"]
    n = np.arange(len(s))[:, None, None]
    i = np.arange(10)[None, :, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    u = z["x"][s, 4]
    prev = z["x"][s, 1]
    assert (z["hs"] == z["off"][1:]).all()
    live = b["mask"]
    for idx in (0, 2):
        bad = (z["x"][s, idx, :, 5] <= 0) & b["alive"]
        print(idx, bad.sum())
        rows, slots = np.where(bad)
        z["x"][s[rows], idx, slots] = prev[rows, slots] if idx == 0 else (prev[rows, slots] + u[rows, slots]) * 0.5
    assert np.all((z["x"][s, :5, :, 5] > 0) | ~b["alive"][:, None])

    def norm(x):
        return np.linalg.norm(x, axis=-1)

    def delta(t1, t2):
        return z["x"][s, t2, :, :2] - z["x"][s, t1, :, :2]

    def align(x, y):
        return (x * y).sum(-1) / (norm(x) * norm(y)).clip(1)

    recent = delta(2, 4)
    old = delta(1, 2)
    long = delta(1, 4)
    early = delta(0, 1)
    base = [
        norm(recent) / 32,
        norm(old) / 32,
        norm(early) / 64,
        norm(delta(3, 4)) / 4,
        align(old, recent),
        align(early, long),
        norm(recent - old) / 40,
        u[:, :, 9],
        u[:, :, 10],
        u[:, :, 11],
        u[:, :, 14] > 0,
        u[:, :, 5] / 100,
        b["killer"][:, None] == np.arange(10),
    ]
    out = {"base": np.stack(base, 2).clip(-2, 2).astype("f")}
    with np.load(RAY) as f, np.load(OTHER) as h:
        print("ray disagreement", (f["forward"] != h["forward"]).sum())
        for key in ("forward", "observer", "target"):
            out[key] = f[key]
    view = z["view"][s, 3][n, i, j]
    aim = degrees(u)[n, i, j]
    clear = u[:, :, 14, None] <= 0
    now = view & (aim <= 55) & clear
    out["static"] = view
    out["visible"] = now
    dist = norm(prev[n, i, :3] - prev[n, j, :3])
    oldaim = degrees(prev)[n, i, j]
    prior = z["view"][s, 0][n, i, j] & (prev[:, :, 14, None] <= 0) & (oldaim <= 55)
    turn = np.maximum(np.exp(-aim / 35) - np.exp(-oldaim / 35), 0)
    counts = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]

    def project(v):
        return (v * live).max(2)

    def rev(v):
        return v[n, j, i % 5]

    env = [
        project(now),
        project(now & ~prior),
        project(prior),
        project(rev(now)),
        project(np.exp(-dist / 650)),
        project(view * np.exp(-aim / 35)),
        project(z["veil"][s, 3][n, i, j]),
        project(out["forward"].any(-1) & ~view),
    ]
    out["geometry"] = np.stack(env, 2).astype("f")
    for name, end in [("recent", -16), ("past", -40)]:
        cues = []
        for key, scale in (("step", 650), ("shot", 1600), ("give", 1600)):
            event = (counts(key, end - 24, end, clock)[n, j] > 0) * np.exp(-dist / scale)
            cues.extend([project(event), project(event * turn)])
        out[name] = np.stack(cues, 2).astype("f")
    # Labels compare observed future endpoint with holding or continuing.
    ys = []
    valid = []
    truth = []
    eligible = []
    for horizon in (8, 16, 32):
        q = np.searchsorted(z["off"], horizon)
        end = z["x"][s, q]
        good = (z["remaining"][s, None] >= horizon) & (end[:, :, 5] > 0) & b["alive"]
        v = delta(4, q)
        progress = (long * v).sum(-1) / (norm(long) ** 2).clip(1)
        ys.append(progress > horizon / 32)
        valid.append(good & (norm(long) >= 10))
        truth.append(z["view"][s, q - 1][n, i, j])
        eligible.append(live & good[:, :, None] & good[n, j])
    out.update(y=np.stack(ys, 2), valid=np.stack(valid, 2), truth=np.stack(truth, 3), eligible=np.stack(eligible, 3))
    assert all(np.isfinite(v).all() for v in out.values())
    print(out["valid"].sum((0, 1)), out["eligible"].sum((0, 1, 2)))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
