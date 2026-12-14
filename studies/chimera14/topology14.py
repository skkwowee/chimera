"""Give players local map shape features at three scales, with a matched zero control."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from edges14 import distances, graph
from features14 import HERE, OUT
from pairnet14 import STAGES, assemble, main
from shared14 import RECIPES as BASE

RECIPES = {"shape": BASE["shared"], "shapeZero": BASE["shared"], "shapeBoth": BASE["sharedBoth"]}


def describe(centers, paths):
    # Coordinates relative to each graph node, never an absolute map identifier.
    parts = []
    for i in range(0, len(centers), 128):
        delta = centers[None, :, :] - centers[i : i + 128, None, :]
        direct = np.linalg.norm(delta, axis=2)
        route = paths[i : i + 128]
        features = []
        for radius in [250, 600, 1200]:
            near = (direct > 0) & (direct <= radius)
            valid = near & (route <= radius)
            count = valid.sum(1).clip(min=1)
            xyz = delta / radius
            avg = (xyz * valid[..., None]).sum(1) / count[:, None]
            offset = xyz - avg[:, None, :]
            cov = np.einsum("bni,bnj->bij", offset * valid[..., None], offset) / count[:, None, None]
            eig = np.linalg.eigvalsh(cov[:, :2, :2])
            features.extend(
                [
                    np.log1p(valid.sum(1)) / 5,
                    valid.sum(1) / near.sum(1).clip(min=1),
                    np.linalg.norm(avg[:, :2], axis=1),
                    avg[:, 2],
                    cov[:, 2, 2],
                    eig[:, 0],
                    eig[:, 1],
                    (np.where(valid, route - direct, 0) / radius).sum(1) / count,
                ]
            )
        parts.append(np.column_stack(features))
    return np.concatenate(parts).astype(np.float32)


def context(d, h):
    meta = json.loads((HERE.parent / "chimera13/geometry.json").read_text())
    out = np.zeros((len(d), 5, 10, 24), dtype=np.float32)
    for name, frame in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta[name]["sha256"]
        tree, paths = graph(path)
        lookup = describe(tree.data, paths)
        ix = frame.index.to_numpy()
        error, node = tree.query(h[ix, -5:, :, :3])
        valid = (error < 180) & (h[ix, -5:, :, 5] > 0)
        out[ix] = lookup[node] * valid[..., None]
        print(name, len(ix), flush=True)
        del tree, paths
    assert np.isfinite(out).all()
    return out


def build(d, h, r, device, *, fresh=False, zero=False):
    path = OUT / "topology.npy"
    if zero:
        shape = np.zeros((len(d), 5, 10, 24), np.float32)
    elif fresh:
        shape = context(d, h)
    elif path.exists():
        shape = np.load(path)
    else:
        shape = context(d, h)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, shape)
        tmp.replace(path)
    edges = distances(d, h, r) if fresh else np.load(OUT / "edges.npy")
    c, x, alive = assemble(d, h, r, device, edges)
    z = torch.as_tensor(shape, device=device)
    return c, torch.cat([x[..., :76], z, x[..., 76:]], -1), alive


def fresh_inputs(d, h, r, device):
    return build(d, h, r, device, fresh=True)


def fresh_zero(d, h, r, device):
    return build(d, h, r, device, fresh=True, zero=True)


if __name__ == "__main__":
    for zero in [False, True]:

        def builder(d, h, r, device, flag=zero):
            return build(d, h, r, device, zero=flag)

        main({k: v for k, v in RECIPES.items() if (k == "shapeZero") == zero}, "topology", STAGES, builder)
