"""Separate source activity, possible listener range and orientation responses."""

import sys

import numpy as np
from contactorder16 import evaluate
from contactpast16 import builder as past
from firstrike16 import I, J
from history16 import DEST, OUT
from orderparts16 import main
from social16 import peer_index


def make(h, events=None, proxy=False, *, survivors=False):
    n = len(h)
    hist = h[:, -9:]
    live = hist[..., 5] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    yaw, pitch = np.deg2rad(hist[..., 3:5]).transpose(3, 0, 1, 2)
    look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)

    # I is listener, J is the emitter. Do not infer hearing through walls.
    def pool(x):
        x = x.reshape(n, 2, 25)
        return np.c_[x.max(2), x.mean(2)]

    def count(x):
        return x.reshape(n, 2, 5).sum(2) / 5

    activity = [count(shots.sum(1).clip(max=5) / 5), count(damage.any(3).any(1)), count(damage.any(2).any(1))]
    if events is not None:
        activity.extend(count((events[:, -4:, :, k, 0] > 0).mean(1)) for k in (0, 1))
    blocks = {k: [] for k in ("range", "response", "prior", "peer")}
    for t in (5, 6, 7):
        x = hist[:, t]
        valid = live[:, t, I] & live[:, t, J]
        hidden = valid & ~view[:, t, I, J] & ~view[:, t - 1, I, J]
        xyz = x[:, :, :3]
        if events is None:
            delta = xyz[:, J] - xyz[:, I]
            dist = np.linalg.norm(delta, axis=-1)
            strength = np.exp(-dist / 1200) * (shots[:, t - 5, J] > 0)
        else:
            ev = events[:, t - 1, J, 1]
            if proxy:
                ev = ev.copy()
                speed = np.linalg.norm(x[:, J, :2] - hist[:, t - 1, J, :2], axis=-1) * 2
                ev[..., 0] = (speed >= 140) & (x[:, J, 10] == 0)
                ev[..., 1] = 0
                ev[..., 2] = 1100
                ev[..., 3:] = xyz[:, J]
            age = ev[..., 1, None] / 32
            listener = xyz[:, I] * (1 - age) + hist[:, t - 1, I, :3] * age
            delta = ev[..., 3:] - listener
            dist = np.linalg.norm(delta, axis=-1)
            strength = (ev[..., 0] > 0) * (dist <= ev[..., 2]) * (ev[..., 2] > 0)
        unit = delta / dist[..., None].clip(min=1)

        def alignment(frame, unit=unit):
            dot = (look[:, frame, I] * unit).sum(-1).clip(-1, 1)
            return np.exp(12 * (dot - 1))

        before = alignment(t - 2)
        early = alignment(t - 1) - before
        start = alignment(t)
        late = alignment(t + 1) - start
        signal = hidden * strength
        # Preserve the original diagnostic by default. Strict tests exclude dead listeners.
        responders = live[:, t + 1] if survivors else live[:, t]
        if survivors:
            signal = signal * responders[:, I]
        changed = signal * late
        peer = peer_index(responders)
        alt = np.take_along_axis(late, peer[:, I] * 5 + J % 5, 1)
        blocks["range"].append(np.c_[pool(valid * strength), pool(signal), pool(signal * start)])
        for name, val in (("response", changed), ("prior", signal * early), ("peer", signal * alt)):
            blocks[name].append(np.c_[pool(val.clip(min=0)), pool((-val).clip(min=0))])
    return np.column_stack(activity), {k: np.mean(v, axis=0) for k, v in blocks.items()}


def builder(h, state, full):
    history = past(h, state, full)["history"]
    gun, fire = make(h)
    baseline = np.c_[history, gun]
    if "--steps" in sys.argv:
        events = np.load(OUT / "demosound-local.npz")["events"]
        activity, cues = make(h, events)
        reference = np.c_[baseline, fire["range"], fire["response"]]
        base = np.c_[reference, activity[:, -4:]]
    else:
        reference = history
        base = baseline
        cues = fire
    distance = np.c_[base, cues["range"]]
    variants = dict(
        activity=base, near=distance, **{k: np.c_[distance, cues[k]] for k in ("response", "prior", "peer")}
    )
    if "--steps" in sys.argv:
        _, motion = make(h, events, proxy=True)
        variants["running"] = np.c_[base, motion["range"], motion["response"]]
        variants["both"] = np.c_[variants["running"], cues["range"], cues["response"]]
    return variants


if __name__ == "__main__":
    steps = "--steps" in sys.argv
    profile = "steporder" if steps else "noiseorder"
    main(builder, profile)
    # Reuse exactly the same fold predictions for the nested comparator.
    for split in ("teams", "maps"):
        path = OUT / f"{profile}-{split}-local.npz"
        ref = (
            np.load(OUT / f"noiseorder-{split}-local.npz")["response"]
            if steps
            else np.load(OUT / f"contactpast-{split}-local.npz")["history"]
        )
        results = dict(np.load(path))
        results["ref"] = ref
        np.savez(path, **results)
    evaluate(
        profile,
        [
            ("counts", "response"),
            ("ref", "activity"),
            ("activity", "near"),
            ("near", "response"),
            ("prior", "response"),
            ("peer", "response"),
            ("ref", "response"),
            *([("running", "response"), ("running", "both")] if steps else []),
        ],
    )
