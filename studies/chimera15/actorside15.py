"""Learn each player's contribution to direction conditional on a five-second change."""

import numpy as np
import torch
from actor15 import behavior
from compactactor15 import geometry
from difference15 import Difference
from normalize15 import prepare
from rate15 import SEEDS
from reproduce15 import cached
from sequence15 import train
from swing15 import DEST, load_forecasts, partition, round_weights
from torch import nn

MODES = ("off", "exchange", "position", "aligned", "detached")


class Side(Difference):
    def __init__(self, *args, kind, records):
        super().__init__(*args, mode="teams")
        self.kind = kind
        self.records = records
        self.effect = nn.Parameter(torch.zeros(6 if kind == "position" else 64, 6))

    def forward(self, c, x, live):
        self.action = behavior(x).reshape(-1, 2, 5, 4, 6).mean(3)
        if self.kind == "position":
            self.position = geometry(x)
        return super().forward(c, x, live)

    def readout(self, c, z, valid):
        base = super().readout(c, z, valid)
        if self.kind == "off":
            return base
        state = self.position if self.kind == "position" else z
        if self.kind == "detached":
            state = state.detach()
        coef = (state @ self.effect).tanh().reshape(-1, 2, 5, 6)

        def score(rotation):
            term = (coef * self.action.roll(rotation, 2)).sum(-1)
            return base + valid.all(1) * (term[:, 0].mean(1) - term[:, 1].mean(1))

        actual = score(int(self.kind == "exchange"))
        if not self.training:
            rotated = torch.stack([score(k).sigmoid() for k in range(1, 5)]).mean(0)
            self.records.append(torch.stack([base.sigmoid(), rotated], 1).detach().cpu().numpy())
        return actual


def check():
    torch.manual_seed(15)
    x = torch.randn(5, 17, 10, 76)
    c = torch.randn(5, 55)
    live = torch.ones(5, 10, dtype=torch.bool)
    live[0, 2] = False
    for kind in MODES[1:]:
        records = []
        model = Side(76, 55, 17, True, kind=kind, records=records).eval()
        base = model(c, x, live)
        base.sum().backward()
        assert model.effect.grad.abs().sum() > 0
        with torch.no_grad():
            model.effect.normal_()
            p = model(c, x, live)
            torch.testing.assert_close(p[0], base[0])
            if kind != "exchange":
                order = [4, 0, 2, 1, 3, 6, 8, 9, 5, 7]
                torch.testing.assert_close(p, model(c, x[:, :, order], live[:, order]))
    print("Direct direction checks passed", flush=True)


def run(prefix="actorside", cls=Side, modes=MODES):
    from coordinate14 import no_map
    from features14 import development
    from search14 import target

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, labels, _ = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], labels)
    inputs = no_map(d, h, r, "cuda")
    truth = target(d, y, "direction")
    t = torch.tensor(truth, device="cuda", dtype=torch.float32)
    reference = cached()[1]
    for mode in modes:
        pred = np.full_like(reference, np.nan)
        extra = np.full((*pred.shape, 2), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            tr = tr[truth[tr] >= 0]
            scaled = prepare(inputs, tr, "all")
            wt = round_weights(d.iloc[tr])
            w = torch.zeros_like(t)
            w[torch.tensor(tr, device="cuda")] = torch.tensor(wt / wt.mean(), device="cuda", dtype=torch.float32)
            for i, seed in enumerate(SEEDS):
                records = []

                def factory(*args, mode=mode, records=records):
                    return cls(*args, kind=mode, records=records)

                pred[i, te] = train(scaled, t, w, tr, te, 17, True, seed, factory=factory, checkpoints=(8,))[0]
                if mode != "off":
                    extra[i, te] = np.concatenate(records)
            print(mode, fold, flush=True)
        assert np.isfinite(pred).all()
        if mode == "off":
            np.testing.assert_allclose(pred, reference, atol=1e-6, rtol=0)
        else:
            assert np.isfinite(extra).all()
            np.save(DEST / f"{prefix}-audit-{mode}.npy", extra)
        np.save(DEST / f"{prefix}-{mode}.npy", pred)


if __name__ == "__main__":
    check()
    run()
