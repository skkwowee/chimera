"""Who could reach the killer's lane? Pool only live teammates,
excluding the hypothetical casualty. No observed future edge as input."""

import numpy as np
from crocoiteirispersonal16 import degrees, rotate
from crocoiteopalpeek16 import RAY, ROOT, context, development, edges, features, fit, g, sample, targets, torch, update

FILE = ROOT / "crocoiteberylnet-cover-local.npz"


def build(z, b, make):
    s = b["s"]
    base = make("full")
    aim = features(z, s)[0].reshape(len(s), 50, 2, 10)[:, :, :, :4].reshape(len(s), 50, 8)
    p, w = edges()
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        rays = f["out"]
    line = rays[:, p, w, 0]
    single = rays[:, p, w, 2:].reshape(len(s), 50, 6)
    direct = np.concatenate([base, aim, line, line * base[:, :, 24:25], line * base[:, :, 25:26], single], 2).astype(
        "f"
    )
    x = z["x"][s, 8]
    live = x[:, :, 5] > 0
    perm = rotate(live)
    idx = np.arange(len(s))[:, None]
    motion = x[:, :, :3] - z["x"][s, 7, :, :3]
    motion[:, :, 2] = 0
    motion *= np.minimum(1, 32 / np.linalg.norm(motion, axis=2, keepdims=True).clip(1))
    slot = np.arange(10)
    ally = (slot // 5 == w[:, None] // 5) & (slot != w[:, None])

    def support(mode):
        fields = []
        for k, t in enumerate((1, 2, 4)):
            pose = x.copy()
            pose[:, :, :3] += motion * t * (-1 if mode == "reverse" else 1)
            if mode == "static":
                pose = x
            sight = z["view"][s, 7] if mode == "static" else rays[:, :, :, int(mode == "reverse"), k]
            threat = np.exp(-degrees(pose) / 15) * sight * (pose[:, :, 14, None] <= 0)
            target = perm[:, p] if mode == "wrong" else p
            response = threat.transpose(0, 2, 1)[idx, target] * ally
            access = sight.transpose(0, 2, 1)[idx, target] * ally
            counter = threat[idx, target] * ally
            ready = response.max(2)
            fields.extend([access.sum(2), ready, counter.max(2), ready * line[:, :, k]])
        return np.stack(fields, 2).astype("f")

    return direct, support


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    board = context(z, b)
    direct, support = build(z, b, make)
    data = {k: support(k) for k in ("project", "static", "reverse", "wrong")}
    data["mute"] = data["static"] * 0
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, v in data.items():
            x = np.concatenate([direct, v], 2)
            b[split + "_" + mode] = fit(x, board, b, tr[:, s], te[:, s], 257, "local")
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
