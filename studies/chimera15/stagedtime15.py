"""Test early teammate assignment followed by refinement with transition timing."""

from curriculum15 import objective, test
from permutation15 import assignment, matrices
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, main
from timing15 import Timing, check, setup


def combined():
    timing = setup()

    def build(inputs, h, r, mode):
        base = timing(inputs, h, r, "both")
        perm = matrices(inputs[0].device)

        def apply(model, batch, cost, t, states, outputs):
            value = base(model, batch, cost, t, states, outputs)
            if model.training_epoch >= 6:
                return value
            _, prior, logp = outputs
            marginal = (prior[:, :, None, None] + logp).logsumexp(1)
            return value + 0.4 * assignment(marginal, states[batch], perm)

        return apply

    return build


if __name__ == "__main__":
    check()
    test()
    main("repeatcurriculum", ("early",), FRESH, extra=objective, save_players=True)
    main("stagedtime", ("combined",), (*SEEDS, *FRESH), extra=combined(), factory=Timing, save_players=True)
