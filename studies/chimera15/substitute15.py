"""Substitute one player's encoded past while preserving the complete last frame."""

import numpy as np
import torch
from fineplayer15 import FRESH, SEEDS, objective
from scene15 import main
from swing15 import DEST, load_forecasts

BLOCKS = {
    "raw": (0, 19),
    "relations": (19, 31),
    "routes": (31, 35),
    "social": (35, 54),
    "activity": (54, 76),
    "all": (0, 76),
}
MODES = (*BLOCKS, "reverse", "peer")


def alter(x, mode):
    a = x.clone()
    if mode == "peer":
        a[:, :-1] = x[:, :-1].reshape(len(x), 16, 2, 5, 76).roll(1, 3).flatten(2, 3)
    elif mode == "reverse":
        a[:, :-1] = x[:, :-1].flip(1)
    else:
        lo, hi = BLOCKS[mode]
        a[:, :-1, :, lo:hi] = x[:, -1:, :, lo:hi]
    torch.testing.assert_close(a[:, -1], x[:, -1])
    return a


def run(prefix="substitute", runs=(*SEEDS, *FRESH), modes=MODES, transform=alter, joint=False, map_transform=None):
    dev, _, _ = load_forecasts()
    pred = np.full((len(runs), len(dev), len(modes), 11 if joint else 10), np.nan, np.float32)

    @torch.no_grad()
    def save(model, inputs, d, y, train, test, i):
        for b in torch.tensor(test, device="cuda").split(256):
            c, x, alive = (v[b] for v in inputs)
            valid = alive.bool()

            def encode(a, model=model):
                z = model.embed(a.transpose(1, 2).flatten(0, 1))
                return model.history(z)[1][0].reshape(len(a), 10, 64)

            def forecast(z, c=c, valid=valid, model=model):
                z = z + model.exchange(z, z, z, key_padding_mask=~valid, need_weights=False)[0]
                return model.readout(c, z, valid)[0][:, [0, 2]].sum(1)

            z = encode(x)
            torch.testing.assert_close(forecast(z), model(c, x, alive)[0][:, [0, 2]].sum(1))
            eye = torch.eye(10, device=x.device, dtype=torch.bool)[None, :, :, None]
            for j, mode in enumerate(modes):
                a = transform(x, mode)
                sub = encode(a)
                changed = torch.where(eye, sub[:, None], z[:, None]).flatten(0, 1)
                p = forecast(changed, c.repeat_interleave(10, 0), valid.repeat_interleave(10, 0)).reshape(len(x), 10)
                if j == 0:
                    single = x.clone()
                    single[:, :, 0] = a[:, :, 0]
                    torch.testing.assert_close(
                        p[:, 0], model(c, single, alive)[0][:, [0, 2]].sum(1), atol=2e-5, rtol=1e-4
                    )
                if joint:
                    p = torch.cat([p, forecast(sub)[:, None]], 1)
                pred[i, b.cpu().numpy(), j] = p.cpu().numpy()

    main(prefix, ("partial",), runs, extra=objective, after_fit=save, map_transform=map_transform)
    assert np.isfinite(pred).all()
    if prefix == "substitute":
        np.testing.assert_allclose(
            np.load(DEST / "substitute-partial.npy"), np.load(DEST / "refitfine-partial.npy"), atol=1e-6, rtol=0
        )
    np.save(DEST / f"{prefix}-altered.npy", pred)


if __name__ == "__main__":
    run()
