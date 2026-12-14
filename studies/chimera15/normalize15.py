"""Normalize replay context using training rows in each development fold."""

import numpy as np
import torch
from sequence15 import Change, run
from sides15 import main

MODES = ("prior", "all", "log")


def prepare(inputs, tr, mode):
    c, x, live = inputs
    assert c.shape[1] == 55 and mode in MODES
    start = 0 if mode == "all" else 39
    block = c[:, start:]
    if mode == "log":
        block = block.sign() * torch.log1p(block.abs())
    data = block[torch.tensor(tr, device=c.device)]
    std, mean = torch.std_mean(data, dim=0, unbiased=False)
    scaled = ((block - mean) / std.clamp_min(1e-5)).clamp(-6, 6)
    scaled[:, std < 1e-5] = 0
    result = torch.cat([c[:, :start], scaled], 1)
    assert torch.isfinite(result).all()
    return result, x, live


def check():
    torch.manual_seed(15)
    c = torch.randn(50, 55)
    tr = np.arange(35)
    c[tr, -1] = 5
    for mode in MODES:
        a = prepare((c, None, None), tr, mode)[0]
        other = c.clone()
        other[35:] = 1e5
        b = prepare((other, None, None), tr, mode)[0]
        torch.testing.assert_close(a[tr], b[tr])
        assert not b[:, -1].any()
        torch.testing.assert_close(a[tr, -15:-1].mean(0), torch.zeros(14), atol=1e-5, rtol=0)
    print("Training-only scaling checks passed", flush=True)


if __name__ == "__main__":
    check()
    run([(17, True, 1, m) for m in MODES], seeds=(315, 415, 515), prefix="norm", table="norm", prepare=prepare)
    main([(17, m) for m in MODES], prefix="norm", factories={m: Change for m in MODES}, prepare=prepare)
