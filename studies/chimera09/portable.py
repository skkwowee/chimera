"""NumPy-only offline Chimera 09 motion forecast for recorded spectator histories."""

import argparse
from pathlib import Path

import numpy as np

MAPS = ("de_mirage", "de_dust2", "de_inferno", "de_ancient")
DEFAULT_WEIGHTS = Path(__file__).with_name("motion_weights.npz")


def prepare(history, side, seconds):
    """history[N,9,5,3] holds raw XY positions and a living flag, oldest to newest at 2 Hz."""
    h = np.asarray(history, dtype=np.float32)
    if h.ndim != 4 or h.shape[1:] != (9, 5, 3) or len(h) == 0 or not np.isfinite(h).all():
        raise ValueError("Expected finite N x 9 x 5 x 3 histories")
    if not np.isin(h[..., 2], [0, 1]).all():
        raise ValueError("Living indicators must be 0 or 1")
    alive = h[:, -1, :, 2].astype(bool)
    if np.any(alive.sum(1) < 2):
        raise ValueError("At least two live teammates are required")
    if np.any(h[:, :, :, 2] < alive[:, None, :]):
        raise ValueError("Live teammates require a full history")
    side = np.broadcast_to(side, (len(h),))
    seconds = np.broadcast_to(seconds, (len(h),))
    if not np.isin(side, [0, 1]).all() or not np.isin(seconds, np.arange(4, 31, 2)).all():
        raise ValueError("Expected T=0 or CT=1 and even seconds 4 through 30 after freeze end")
    position = h[..., :2] / np.float32(1000)
    moves = np.diff(position, axis=1) * 10

    def norm(x):
        return np.sqrt((x * x).sum(axis=-1))

    speeds = norm(moves)
    edges = []
    masks = []
    for i in range(5):
        for j in range(i + 1, 5):
            dist = norm(position[:, :, i] - position[:, :, j])
            u, w = speeds[:, :, i], speeds[:, :, j]
            v, z = moves[:, :, i], moves[:, :, j]
            extras = np.concatenate([(u + w) * 0.5, np.abs(u - w), norm(v - z), norm((v + z) * 0.5)], axis=1)
            edges.append(np.concatenate([dist, np.diff(dist, axis=1) * 10, np.clip(extras, 0, 3)], axis=1))
            masks.append(alive[:, i] & alive[:, j])
    context = np.column_stack([side, alive.sum(axis=1) / 5, seconds / 16]).astype(np.float32)
    return np.stack(edges, axis=1), np.stack(masks, axis=1), context


def forecast(history, side, seconds, map_name, weights=DEFAULT_WEIGHTS, return_blocks=False):
    """Probability of >100-unit mean separation growth over 5 seconds. Unknown maps use the shared head."""
    e, valid, ctx = prepare(history, side, seconds)
    names = np.broadcast_to(map_name, (len(e),))
    with np.load(weights, allow_pickle=False) as file:
        params = {k: file[k] for k in file.files}

    def layer(x, key):
        return x @ params[key + ".weight"][_s].T + params[key + ".bias"][_s]

    def silu(x):
        return x / (1 + np.exp(-np.clip(x, -80, 80)))

    scores = []
    for _s in range(15):
        z = silu(layer(silu(layer(e, "encoder.0")), "encoder.2"))
        pooled = np.concatenate(
            [
                np.sum(z * valid[:, :, None], axis=1) / valid.sum(1, keepdims=True).astype(np.float32),
                np.max(np.where(valid[:, :, None], z, -np.inf), axis=1),
                ctx,
            ],
            axis=1,
        )
        logits = np.empty(len(e), dtype=np.float32)
        for key, idx in [("head", ~np.isin(names, MAPS))] + [
            (f"local.{i}", names == name) for i, name in enumerate(MAPS)
        ]:
            if idx.any():
                logits[idx] = layer(silu(layer(pooled[idx], key + ".0")), key + ".2")[:, 0]
        scores.append(1 / (1 + np.exp(-np.clip(logits, -80, 80))))
    blocks = np.stack(scores).reshape(5, 3, len(e)).mean(axis=1)
    return blocks if return_blocks else blocks.mean(axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="NPZ containing history, side, seconds and map_name")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as file:
        result = forecast(file["history"], file["side"], file["seconds"], file["map_name"], args.weights)
    for p in result:
        print(f"{p:.8f}")
