"""Learn future replay flag occurrence from position and movement alone."""

import numpy as np
import torch
from equal15 import extra
from fineplayer15 import FRESH, SEEDS
from scene15 import Scene, main
from swing15 import DEST, load_forecasts
from torch import nn
from torch.nn import functional as F
from transitions15 import shuffled

MODES = ("two", "peer", "five", "fivepeer")


class Mark(Scene):
    def __init__(self, mode):
        super().__init__(mode)
        self.flag = nn.Linear(64, 1)
        with torch.no_grad():
            self.flag.bias.fill_(-2.5)

    def readout(self, c, z, valid):
        self.mark = self.flag(z).squeeze(2)
        return super().readout(c, z, valid)


def labels(a, idx, active):
    i = np.flatnonzero(idx >= 0)
    future = a[idx[i], 7:17, :, 0] > 0
    np.testing.assert_array_equal(a[i, -1], a[idx[i], 6])
    target = np.full((len(idx), 10, 2), -1, dtype=np.int64)
    target[i] = np.where(active[i, :, None], np.stack([future[:, :4].any(1), future.any(1)], 2), -1)
    return target


def run(prefix="nextmark", modes=MODES, target_fn=None, transfer=False):
    dev, _, _ = load_forecasts()
    runs = (*SEEDS, *FRESH)
    if target_fn is None:
        a = np.load(DEST / "observed_local.npy", mmap_mode="r")
    saved = {}
    for mode in modes:
        pred = np.full((len(runs), len(dev), 10), np.nan, np.float32)

        def views(d, h, r, idx, inputs, t, states, mode):
            lab = labels(a, idx, h[:, -1, :, 5] > 0) if target_fn is None else target_fn(h, idx)
            if mode.endswith("peer"):
                lab = shuffled(lab)
            saved["target"] = torch.tensor(lab[:, :, int(mode.startswith(("five", "arrival")))], device=t.device)
            return inputs, t, states, None

        def objective(inputs, h, r, mode):
            partial = extra(inputs, h, r, "partial")

            def apply(model, batch, cost, t, states, outputs):
                target = saved["target"][batch]
                known = target >= 0
                aux = F.binary_cross_entropy_with_logits(model.mark, target.clamp_min(0).float(), reduction="none")
                return partial(model, batch, cost, t, states, outputs) + 0.5 * (aux * known).sum(1) / known.sum(
                    1
                ).clamp_min(1)

            return apply

        @torch.no_grad()
        def save(model, inputs, d, y, train, test, i, pred=pred):
            for b in torch.tensor(test.copy(), device="cuda").split(512):
                model(*(v[b] for v in inputs))
                pred[i, b.cpu().numpy()] = model.mark.sigmoid().cpu().numpy()

        main(
            prefix,
            (mode,),
            runs,
            extra=objective,
            training_views=views,
            factory=Mark,
            after_fit=save,
            map_transform=(lambda inputs, mode: inputs) if transfer else None,
        )
        assert np.isfinite(pred).all()
        np.save(DEST / f"{prefix}-aux-{mode}.npy", pred)


if __name__ == "__main__":
    run()
