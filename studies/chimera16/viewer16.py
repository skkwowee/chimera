"""Build a local anonymous ten-player visibility matrix for development use."""

import base64
import json
import sys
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
    from firstrike16 import I, J

    credit = np.load(OUT / "fallcredit-maps-local.npz")
    terms = credit["terms"]
    left = terms[:, :, 0] @ np.eye(10)[I] + (terms[:, :, 1] + terms[:, :, 2]) @ np.eye(10)[J]
    right = (terms[:, :, 0] + terms[:, :, 2]) @ np.eye(10)[I] + terms[:, :, 1] @ np.eye(10)[J]
    np.testing.assert_allclose((left + right) / 2, credit["players"], atol=1e-12)
    for value in (left, right):
        np.testing.assert_allclose(value.sum(1) + credit["base"] + credit["clipping"], credit["pred"], atol=1e-12)
    ready = np.load(OUT / "readystate-local.npy")[:n, -1]
    status = ready[:, :, 0].copy()
    status[(status >= 4) & (ready[:, :, 1] == 0)] = 6
    status[ready[:, :, 2] == 1] = 7
    idx = dev.set_index(["series", "demo", "round", "seconds"]).index

    def adjacent(seconds):
        return idx.get_indexer(dev.assign(seconds=dev.seconds + seconds).set_index(idx.names).index).tolist()

    change = np.load(OUT / "covervalue-maps-support-local.npz")["change"]
    hit = np.load(OUT / "gunearly-maps-local.npz")["hidden"][:, :100:2]
    assert hit.shape == change.shape == (n, 50) and np.isfinite(change).all()
    assert (hit >= 0).all() and hit.sum(1).max() <= 1.00001
    inactive = ~(live[:, 1, I] & live[:, 1, J])
    assert abs(change[inactive]).max() < 1e-10
    np.testing.assert_array_equal(5 * I + J % 5, np.arange(50))
    np.testing.assert_array_equal((codes != 255) & ((codes & 7) == 0) & (flash[..., None] == 0), info["unimpaired"][:n])
    packed = np.stack([hit, change], axis=-1).astype("<f4")
    adjusted = np.clip(credit["pred"] + change.sum(1), 0, 1)
    np.testing.assert_allclose(
        np.clip(credit["pred"] + packed[..., 1].sum(1, dtype=float), 0, 1), adjusted, atol=1e-8, rtol=0
    )
    data = dict(
        cover=base64.b64encode(packed.tobytes()).decode(),
        adjusted=adjusted.tolist(),
        before=adjacent(-5),
        after=adjacent(5),
        estimates=np.column_stack([credit["base"], credit["pred"], credit["clipping"]]).tolist(),
        allocation=np.round(np.stack([left, right], 1) * 100, 6).tolist(),
        status=status.tolist(),
        predictions=estimates,
        start=first,
        live=live.astype(int).tolist(),
        flash=flash.tolist(),
        maps=d["map"][:n].tolist(),
        seconds=d.seconds[:n].tolist(),
        codes=base64.b64encode(codes.tobytes()).decode(),
    )
    if "--turns" in sys.argv:
        from competition16 import degrees

        z = np.load(OUT / "turnview-maps-local.npz")
        np.testing.assert_allclose(z["base"], adjusted, atol=1e-9)
        x = h[:n, -2].copy()
        initial = degrees(x)[:, I, J]
        x[:, :, 3:5] = h[:n, -1, :, 3:5]
        frozen = degrees(x)[:, I, J]
        current = degrees(h[:n, -1])[:, I, J]
        delta = z["turn"] - z["precise"]
        assert abs(delta[inactive]).max() < 1e-9
        packed = np.stack([initial, frozen, current, delta], axis=-1).astype("<f4")
        assert np.isfinite(packed).all()
        raw = adjusted + z["precise"].sum(1)
        np.testing.assert_allclose(raw.clip(0, 1), z["prior"], atol=1e-10)
        np.testing.assert_allclose((raw + packed[..., 3].sum(1, dtype=float)).clip(0, 1), z["pred"], rtol=0, atol=1e-8)
        data.update(
            turns=base64.b64encode(packed.tobytes()).decode(),
            comparison=np.column_stack([z["prior"], z["pred"]]).tolist(),
        )
    if "--timing" in sys.argv:
        from pathtrade16 import C

        timed = np.load(OUT / "timedtrade-maps-local.npz")
        clock = timed["clock"]
        mass = credit["joint"].reshape(n, 50)
        reply = (clock[..., None] * timed["forward"]).sum(2)
        np.testing.assert_allclose(clock.sum(2), 1)
        assert reply.sum(2).max() <= 1.000001 and mass.sum(1).max() <= 1.000001
        assert reply[~live[:, 1, C]].max() < 1e-8
        packed = np.concatenate([mass[..., None], clock, reply], axis=2).astype("<f4")
        assert np.isfinite(packed).all()
        data["timing"] = base64.b64encode(packed.tobytes()).decode()
    page = Path(__file__).with_name("viewer16.html").read_text()
    (OUT / "visibility.html").write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    print(
        "Example", first, "windows", n, "estimated flash count", int((flash[first, 1] > 0).sum()), "smoke", smoke[first]
    )


if __name__ == "__main__":
    main()
