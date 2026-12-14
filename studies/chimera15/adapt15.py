"""Transfer a fold-local scene encoder to direction with four adaptation schedules."""

import numpy as np
import torch
from difference15 import Difference
from normalize15 import prepare
from rate15 import SEEDS as HEAD
from repeatscene15 import SEEDS as NEW
from scene15 import SEEDS, main
from swing15 import DEST, load_forecasts, round_weights
from torch.nn import functional as F

MODES = ("scratch", "frozen", "full", "delayed", "slow")
PARTS = ("embed", "history", "exchange")


def adapt(source, inputs, d, y, train, test, i, pred):
    tr = train[np.isin(y[train], [0, 2])]
    features = prepare(inputs, tr, "all")
    w = round_weights(d.iloc[tr])
    device = inputs[0].device
    weights = torch.zeros(len(d), device=device)
    tr = torch.tensor(tr, device=device)
    te = torch.tensor(test, device=device)
    weights[tr] = torch.tensor(w / w.mean(), device=device, dtype=torch.float32)
    target = torch.tensor(y == 2, device=device, dtype=torch.float32)
    for mode in MODES:
        torch.manual_seed(HEAD[i])
        model = Difference(76, 55, 17, True, mode="teams").to(device)
        shared = []
        for name in PARTS:
            layer = getattr(model, name)
            if mode != "scratch":
                layer.load_state_dict(getattr(source, name).state_dict())
            shared.extend(layer.parameters())
        head = [*model.out.parameters(), *model.bias.parameters()]
        opt = torch.optim.AdamW(
            [dict(params=head), dict(params=shared, lr=0.0002 if mode == "slow" else 0.002)],
            lr=0.002,
            weight_decay=0.03,
        )
        for epoch in range(8):
            for p in shared:
                p.requires_grad_(mode != "frozen" and (mode != "delayed" or epoch >= 4))
            for batch in tr[torch.randperm(len(tr), device=device)].split(384):
                z = model(*(a[batch] for a in features))
                cost = F.binary_cross_entropy_with_logits(z, target[batch], weight=weights[batch])
                opt.zero_grad(set_to_none=True)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
        model.eval()
        with torch.no_grad():
            pred[mode][i, test] = (
                torch.cat([model(*(a[b] for a in features)).sigmoid() for b in te.split(512)]).cpu().numpy()
            )
        if mode == "frozen":
            for name in PARTS:
                for a, b in zip(getattr(source, name).parameters(), getattr(model, name).parameters(), strict=True):
                    assert torch.equal(a, b)


def run():
    from functools import partial

    _, y, _ = load_forecasts()
    pred = {mode: np.full((len(HEAD), len(y)), np.nan) for mode in MODES}
    main("adapt", ("marginal",), (*SEEDS, *NEW), after_fit=partial(adapt, pred=pred))
    for value in pred.values():
        assert np.all((value >= 0) & (value <= 1))
    np.savez(DEST / "adapt.npz", **pred)


if __name__ == "__main__":
    run()
