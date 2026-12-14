"""Increase training weight for selected observed contexts within each fold."""

import numpy as np
import torch
from sequence15 import run


def groups(h):
    active = h[:, -1, :, 5] > 0
    walking = ((h[:, -1, :, 10] > 0) & active).sum(1) >= 3
    ten = active.all(1)
    return {"ten": ten, "walk": walking, "either": ten | walking, "both": ten & walking}


def reweight(w, tr, h, name):
    group, factor = name.split("_")
    idx = torch.tensor(tr, device=w.device)
    selected = groups(h)[group][tr]
    values = w[idx] * torch.tensor(np.where(selected, float(factor), 1), device=w.device, dtype=w.dtype)
    result = w.clone()
    result[idx] = values * (w[idx].sum() / values.sum())
    torch.testing.assert_close(result[idx].sum(), w[idx].sum())
    return result


if __name__ == "__main__":
    grid = [
        (17, True, 1, v) for v in ["ten_2", "walk_2", "either_2", "both_2", "ten_4", "walk_4", "either_4", "both_4"]
    ]
    run(grid, seeds=(315, 415, 515), prefix="focus", table="focus", reweight=reweight)
