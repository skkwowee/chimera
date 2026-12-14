"""Resolve stable five-second outcomes into equal reductions and no reductions."""

import numpy as np
import torch
from scene15 import SEEDS, main
from swing15 import DEST, load_forecasts

MODES = {"control": 0.0, "partial": 0.5, "full": 1.0}


def none_prob(outputs, alive):
    _, prior, logp = outputs
    log_active = logp[..., 1:].logsumexp(-1)
    return (prior + (log_active * alive[:, None, :].bool()).sum(-1)).logsumexp(1).exp()


def extra(inputs, h, r, mode):
    def apply(model, batch, cost, t, states, outputs):
        if not MODES[mode]:
            return cost
        known = states[batch].ge(0).any(-1) & (t[batch] == 1)
        none = none_prob(outputs, inputs[2][batch])
        stable = outputs[0][:, 1]
        prob = torch.where((states[batch] == 0).any(-1), stable - none, none)
        return cost + MODES[mode] * known * (stable.clamp_min(1e-8).log() - prob.clamp_min(1e-8).log())

    return apply


def run(prefix="equal", seeds=SEEDS, start=0):
    dev, _, _ = load_forecasts()
    for mode in MODES:
        pred = np.full((len(seeds), len(dev)), np.nan)

        @torch.no_grad()
        def save(model, inputs, d, y, train, test, i, pred=pred):
            for b in torch.tensor(test, device="cuda").split(512):
                outputs = model(*(x[b] for x in inputs))
                none = none_prob(outputs, inputs[2][b])
                assert (none <= outputs[0][:, 1] + 1e-6).all()
                pred[i, b.cpu().numpy()] = none.cpu().numpy()

        main(f"{prefix}-{mode}", (mode,), seeds, extra=extra, after_fit=save)
        assert np.isfinite(pred).all()
        np.save(DEST / f"{prefix}-none-{mode}.npy", pred)
        if mode == "control":
            np.testing.assert_allclose(
                np.load(DEST / f"{prefix}-control-control.npy"),
                np.load(DEST / "refitscene-marginal.npy")[start : start + len(seeds)],
                atol=1e-6,
                rtol=0,
            )


if __name__ == "__main__":
    run()
