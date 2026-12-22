"""Mimetite. Anonymous bombsite reach at each development miss.
Use radar boxes and nav routes from Selenite. Sort later. Expose
a bomb timer and planter coordinates only after the plant tick.
"""

import numpy as np
from adamiteextra16 import FILE as REF
from adamitenet16 import RAYS, ROOT, align, development
from erythriteprice16 import m, read
from history16 import DEST
from seleniteview16 import approach

FILE = ROOT / "mimetitesite-access-local.npz"


def access(z):
    d = development()[0]
    with np.load(RAYS) as f:
        ix = align(f, z)
        pose = f["pose"][ix]
        stride = f["stride"][ix]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    seconds = np.zeros(len(meta))
    timer = np.zeros(len(meta))
    post = np.zeros(len(meta), bool)
    location = np.zeros((len(meta), 3))
    for (s, demo), idx in meta.groupby(["series", "demo"]).indices.items():
        name = f"{s}_{demo}"
        rn = meta["round"].to_numpy()[idx] - 1
        with np.load(m.OUT / "smokecenters_local" / (name + ".npz")) as f:
            elapsed = z["t"][idx] - f["rounds"][rn, 0]
        bomb = np.load(DEST / "clock_local" / (name + ".npy"))[rn]
        done = np.isfinite(bomb[:, 0]) & (elapsed >= bomb[:, 0])
        seconds[idx] = elapsed / 64
        timer[idx[done]] = (elapsed[done] - bomb[done, 0]) / 64
        post[idx] = done
        location[idx[done]] = bomb[done, 1:]
    assert np.isfinite(location).all() and seconds.min() >= 0
    print("plant", post.sum(), "elapsed", np.percentile(seconds, [0, 50, 95, 100]), "timer", timer.max(), flush=True)
    live = z["live"]
    a = approach(d, dict(x=pose[:, None].repeat(2, 1), r=z["r"], live=live))
    # Hold heading and velocity for half a second. No wall correction.
    new = pose.copy()
    new[:, :, :3] += 32 * stride
    b = approach(d, dict(x=new[:, None].repeat(2, 1), r=z["r"], live=live))

    def proximity(x):
        return np.exp(-np.linalg.norm(x[:, :, :3] - location[:, None], axis=2) / 650) * live * post[:, None]

    print("access", a.mean(), b.mean(), flush=True)
    return dict(
        seconds=seconds,
        timer=timer,
        post=post,
        a=a.astype("f"),
        b=b.astype("f"),
        bomb=proximity(pose).astype("f"),
        nextbomb=proximity(new).astype("f"),
    )


if __name__ == "__main__":
    z, _, _ = read(REF)
    np.savez(FILE, **{k: z[k] for k in ("r", "t", "u")}, **access(z))
