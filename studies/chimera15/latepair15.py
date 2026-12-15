"""Rank late changes against stable windows with a matched all-change control."""

import torch
from equal15 import extra
from scene15 import main
from torch.nn.functional import softplus
from transitions15 import targets

MODES = ("allpairs", "latepairs", "hardlate")


def penalty(q, positive, negative, hard):
    logit = q[:, [0, 2]].sum(1).clamp_min(1e-8).log() - q[:, 1].clamp_min(1e-8).log()
    if hard:
        # Rank negatives by their predicted change probability in the training batch.
        order = logit.detach().masked_fill(~negative, -torch.inf).argsort(descending=True).argsort()
        negative = negative & (order * 10 < negative.sum())
    pair = positive[:, None] & negative[None, :]
    score = softplus(logit[None, :] - logit[:, None]) * pair
    return (score.sum(1) + score.sum(0)) * (0.5 * len(logit)) / pair.sum().clamp_min(1)


def setup():
    from features14 import development

    d, h, r, _ = development()
    states, idx = targets(d, h, r)
    early = (states[:, :, 0] == 0).reshape(-1, 2, 5).sum(2)
    linked = torch.tensor(idx >= 0, device="cuda")
    stable = torch.tensor(early[:, 0] == early[:, 1], device="cuda")

    def objective(inputs, h, r, mode):
        base = extra(inputs, h, r, "partial")

        def apply(model, batch, cost, t, labels, outputs):
            value = base(model, batch, cost, t, labels, outputs)
            pos = linked[batch] & (t[batch] != 1)
            neg = linked[batch] & (t[batch] == 1)
            if mode != "allpairs":
                pos = pos & stable[batch]
            return value + 0.1 * penalty(outputs[0], pos, neg, mode == "hardlate")

        return apply

    return objective


def check():
    logits = torch.tensor([[-2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [0.0, 0.0, 0.0]], requires_grad=True)
    q = logits.softmax(1)
    pos = torch.tensor([False, True, False])
    neg = ~pos
    for hard in (True, False):
        loss = penalty(q, pos, neg, hard)
        assert loss.mean() < penalty(q, neg, pos, hard).mean()
        assert not penalty(q, ~neg, ~neg & neg, hard).any()
        torch.testing.assert_close(loss, penalty(q.flip(1), pos, neg, hard))
        assert torch.isfinite(torch.autograd.grad(loss.mean(), logits, retain_graph=True)[0]).all()


if __name__ == "__main__":
    check()
    main("latepair", MODES, extra=setup(), save_players=True)
