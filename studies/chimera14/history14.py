"""Accumulate earlier observed context within a round without using later samples."""

import numpy as np
import torch
from joint14 import main
from social14 import social_inputs

STAGES = (2, 3, 5, 8, 12, 16, 20)
RECIPES = {
    "past": dict(kind="joint", exponent=1.0),
    "pastSwing": dict(kind="joint", exponent=0.5, direction_weight=0.35),
    "pastNow": dict(kind="joint", exponent=1.0, frames=1),
    "pastShort": dict(kind="joint", exponent=1.0, frames=5),
}


def prior(d, h):
    assert len(d) == len(h)
    # Each window ends at seconds and spans the preceding eight seconds.
    groups = ["series", "demo", "round"]
    time = d.seconds.to_numpy()
    assert not d.duplicated([*groups, "seconds"]).any()
    result = np.zeros((len(d), 16), np.float32)
    alive = h[..., 5] > 0
    counts = alive.reshape(len(d), 17, 2, 5).sum(-1)
    hp = h[..., 5].reshape(len(d), 17, 2, 5).sum(-1)
    travel = np.linalg.norm(np.diff(h[..., :3], axis=1), axis=-1)
    movement = (travel * alive[:, 1:]).reshape(len(d), 16, 2, 5).sum(-1)
    plant = h[:, :, 0, 13] > 0
    for ix in d.groupby(groups, sort=False).indices.values():
        last = -100
        for i in ix[np.argsort(time[ix])]:
            gap = time[i] - last
            if gap > 8:
                start = time[i] - 8
                loss = np.full(2, start, dtype=float)
                damage = loss.copy()
                distance = np.zeros(2)
                initial = counts[i, 0]
                initial_hp = hp[i, 0]
                duration = 0.0
                offset = 0
            else:
                offset = 16 - int(gap * 2)
            # Process only newly visible intervals and restart after any gap.
            duration = (
                duration + 0.5 * (16 - offset)
                if plant[i, offset:].all()
                else 0.5 * np.cumprod(plant[i, offset:][::-1]).sum()
            )
            distance += movement[i, offset:].sum(0)
            for series, stamp in [(counts, loss), (hp, damage)]:
                changes = series[i, offset + 1 :] < series[i, offset:-1]
                rev = changes[::-1]
                changed = rev.any(0)
                stamp[changed] = time[i] - 0.5 * rev.argmax(0)[changed]
            elapsed = time[i] - start
            result[i] = [
                duration,
                duration**2,
                elapsed,
                duration * (counts[i, -1, 0] - counts[i, -1, 1]),
                *(time[i] - loss),
                *(time[i] - damage),
                *(initial - counts[i, -1]),
                *(initial_hp - hp[i, -1]),
                *distance,
                *(distance / elapsed),
            ]
            last = time[i]
    assert np.isfinite(result).all()
    return result


def past_inputs(d, h, r, device):
    c, x, alive = social_inputs(d, h, r, device)
    return torch.cat([c, torch.tensor(prior(d, h), device=device)], 1), x, alive


if __name__ == "__main__":
    main(RECIPES, "past", STAGES, past_inputs)
