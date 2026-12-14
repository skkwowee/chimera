"""Test player identity and movement labels under the finer stable-count objective."""

from equal15 import extra
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, loss, main


def objective(inputs, h, r, mode):
    apply = extra(inputs, h, r, "partial")

    def score(model, batch, cost, t, states, outputs):
        if mode in ("noaux", "marginalstatus"):
            cost = loss(outputs, t[batch], states[batch], mode)
        return apply(model, batch, cost, t, states, outputs)

    return score


if __name__ == "__main__":
    main(
        "fineplayer",
        ("partial", "shuffle", "marginalstatus", "noaux"),
        (*SEEDS, *FRESH),
        extra=objective,
        save_players=True,
    )
