"""Other attackers at injury time. Development spectator forecasts only."""

import numpy as np
from worldinjuryrisk16 import data, degrees, outcomes, rotate, score_models


def evaluate(d, z, use, x, a, b, clear, helper, direct, win, cues, log, *, extension=None, with_log=False):
    ix = np.flatnonzero(use)
    t = z["tick"][ix]
    n = len(d)
    r = np.arange(n)
    zero = np.zeros(n, int)
    hits = outcomes(z, ix, t, zero, a, b, log)
    stamps = {k: hits[k] for k in ("flank", "injured_death")}
    stamps["late"] = np.where(hits["flank"] >= 16, hits["flank"], 999)
    tasks = {k: v <= 64 for k, v in stamps.items()}
    tasks["winner"] = win.astype(bool)
    live = x[:, :, 5] > 0
    other = live & (np.arange(10) // 5 == a[:, None] // 5) & (np.arange(10) != a[:, None])
    line = clear[r, :, b] & other
    near = np.exp(-np.linalg.norm(x[:, :, :3] - x[r, b, None, :3], axis=2) / 600)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    shot, step = cues[:, :, 0], cues[:, :, 1]
    base = np.c_[direct, (near * other).max(1), (shot * other).max(1), (step * other).max(1)]
    sight = np.c_[
        base, line.sum(1), (near * line).max(1), (shot * line).max(1), (step * line).max(1), (ready & line).any(1)
    ]
    prev = z["x"][ix, np.flatnonzero(z["off"] == -8).item()]
    perm = rotate(other)

    def alignment(src):
        copy = x.copy()
        copy[:, :, 3:5] = src
        return np.exp(-degrees(copy)[r, :, b] / 16) * line

    def model(v):
        return np.c_[sight, v.max(1), (v * shot).max(1), (v * ready).max(1)]

    current = alignment(x[:, :, 3:5])
    frozen = alignment(prev[:, :, 3:5])
    wrong = alignment(x[r[:, None], perm, 3:5])
    assert np.allclose(current[other.sum(1) < 2], wrong[other.sum(1) < 2])
    # Compare with other opposing targets available to each potential second shooter.
    aim = np.exp(-degrees(x) / 16) * clear * helper[:, None, :]
    alternate = aim.max(2) * other
    bank = dict(
        base=base,
        line=sight,
        aim=model(current),
        peer=model(wrong),
        frozen=model(frozen),
        choice=np.c_[model(current), alternate.max(1), (current - alternate).max(1), (current - frozen).max(1)],
    )
    print("counts", n, line.any(1).sum(), (other.sum(1) > 1).sum(), {k: int(v.sum()) for k, v in tasks.items()})
    assert all(np.isfinite(v).all() for v in bank.values())
    if extension is not None:
        if with_log == "helpers":
            return extension(d, bank, hits, z, ix, a, b, t, log, x, prev, clear, helper, cues)
        if with_log:
            return extension(d, bank, win, hits, z, ix, a, b, t, log)
        return extension(d, bank, win, hits)
    pairs = (
        [(k, "rate") for k in bank]
        + [(k, "base") for k in bank if k != "base"]
        + [("aim", k) for k in ("line", "peer", "frozen")]
        + [("choice", "aim")]
    )
    score_models(d, t, zero, stamps, bank, tasks, pairs, "worldinjurycrossaim16")


if __name__ == "__main__":
    data(extension=evaluate)
