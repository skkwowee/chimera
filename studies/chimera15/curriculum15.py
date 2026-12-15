"""Move the same amount of within-team assignment supervision across training epochs."""

from equal15 import extra
from permutation15 import assignment, check, matrices
from scene15 import main

MODES = {
    "early": (0.4,) * 6 + (0.0,) * 6,
    "late": (0.0,) * 6 + (0.4,) * 6,
    "flat": (0.2,) * 12,
    "alternating": (0.4, 0.0) * 6,
}


def objective(inputs, h, r, mode):
    base = extra(inputs, h, r, "partial")
    perm = matrices(inputs[0].device)

    def apply(model, batch, cost, t, states, outputs):
        cost = base(model, batch, cost, t, states, outputs)
        scale = MODES[mode][model.training_epoch]
        if scale == 0:
            return cost
        _, prior, logp = outputs
        marginal = (prior[:, :, None, None] + logp).logsumexp(1)
        return cost + scale * assignment(marginal, states[batch], perm)

    return apply


def test():
    check()
    for weights in MODES.values():
        assert len(weights) == 12 and abs(sum(weights) - 2.4) < 1e-9
    assert MODES["early"] == MODES["late"][::-1]


if __name__ == "__main__":
    test()
    main("curriculum", MODES, extra=objective, save_players=True)
