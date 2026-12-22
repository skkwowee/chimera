"""Schefferite. Smoke and flash as uncertain evidence.

Compare erasing covered rays to separating the screen into mutually
exclusive categories. Each channel represents one directed relation
or a count of such relations to teammates. Split the static camera
screen into clear, smoke-intersected, and no smoke but positive flash.
For nonlinear summaries such as mutual sight use differences of the
nested summaries. Preserve unfiltered geometry by summing the parts.
Flash is the reported pose value. A nonzero report is not proof
of blindness. All arms have identical dimensions. Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from johannsenitenet16 import ROOT, data, development, fit, g, tensor, torch
from schefferitenet16 import FILE as BASE

FILE = ROOT / "schefferitelayer-views-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = data(d)
    with np.load(BASE) as f:
        for k in ("r", "t", "u", "win", "y"):
            np.testing.assert_array_equal(z[k], f[k])
        wall, smoke, screen, margin = (f[k] for k in ("wall", "smoke", "view", "margin"))
    fog = wall - smoke
    flash = smoke - screen
    zero = np.zeros_like(fog)
    assert (fog >= 0).all() and (flash >= 0).all()
    panels = dict(
        raw=(wall, zero, zero),
        hard=(screen, zero, zero),
        veil=(smoke, fog, zero),
        separate=(screen, fog, flash),
        layer=(wall, fog, flash),
    )
    y = tensor(z["y"])
    w = tensor(z["win"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}

    def design(panel):
        extra = np.concatenate([*panels[panel], np.broadcast_to(margin[:, None], (*z["ok"].shape, 2))], 2)
        return tensor(np.concatenate([x["support"], extra * z["ok"][:, :, None]], 2).astype("f"))

    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for tag in panels:
            if split != "strict" and tag in ("hard", "veil"):
                continue
            v = dict(real=design(tag))
            results = [fit(v, y, w, tr, te, "named", seed)["real"] for seed in (461, 462)]
            p = np.mean(results, axis=0)
            np.testing.assert_allclose(p[:, :28].reshape(-1, 4, 7).sum(2), 1, atol=1e-6)
            save[split + "_" + tag] = p
            print(split, tag, ((1 - p[:, 0:28:7] - (z["y"] > 0).astype(float)) ** 2).mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
