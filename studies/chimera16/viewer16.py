"""Build a local anonymous ten-player visibility matrix for development use."""

import base64
import json
from pathlib import Path

import numpy as np
from history16 import OUT, development, load_forecasts
from perception16 import channels


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    info = channels(h, True)
    live = h[:n, -2:, :, 5] > 0
    valid = live[:, :, :, None] & live[:, :, None, :] & ~np.eye(10, dtype=bool)
    spots = np.load(OUT / "spots-local.npy", mmap_mode="r")[:n, -2:]
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[:n]
    flags = (~info["view"][:n]).astype(int) + 2 * (~info["wall"][:n]) + 4 * info["smoke"][:n] + 8 * spots
    codes = np.where(valid, flags + 16 * rays.sum(-1).astype(int), 255).astype("u1")
    assert np.array_equal((codes != 255) & ((codes & 7) == 0), info["clear"][:n])
    flash = np.ceil(info["flash"][:n] * 100).astype(int)
    ids = np.arange(10) // 5
    exposed = info["available"][:n, 1] & (ids[:, None] != ids)
    smoke = (exposed & info["smoke"][:n, 1]).sum((1, 2))
    score = (
        smoke.clip(max=2)
        + 2 * (flash[:, 1] > 0).any(1)
        + (exposed & ~info["smoke"][:n, 1]).sum((1, 2)).clip(max=2)
        + live[:, 1].all(1)
    )
    first = int(score.argmax())
    estimates = []
    for profile, key in (("detour", "directed"), ("sight", "wall"), ("obscure", "both")):
        p = np.load(OUT / f"{profile}-maps-local.npz")[key]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        estimates.append(np.rint(p * 10000).astype(int).tolist())
    data = dict(
        predictions=estimates,
        start=first,
        live=live.astype(int).tolist(),
        flash=flash.tolist(),
        maps=d["map"][:n].tolist(),
        seconds=d.seconds[:n].tolist(),
        codes=base64.b64encode(codes.tobytes()).decode(),
    )
    page = Path(__file__).with_name("viewer16.html").read_text()
    (OUT / "visibility.html").write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print(
        "Example", first, "windows", n, "estimated flash count", int((flash[first, 1] > 0).sum()), "smoke", smoke[first]
    )


if __name__ == "__main__":
    main()
