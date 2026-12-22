"""Prehnite. Rebuild Dioptase under the memory-efficient fold gather.

Require identical archived forecasts and keep two extra short time
bins. The strict balance variant separately asks whether explicitly
training the signed health error helps with that target, starting
from the original model. Development only, spectator clocks.
"""

import numpy as np
from dioptasenet16 import path as prior
from monaziteear16 import SPLIT
from prehnitenet16 import OUT, Health, compact, future, parent, run, save, setup


def path(s, k):
    return OUT / f"prehnitebase-{s}-{k}-local.npz"


class Direction(Health):
    def loss(self, output, y, actor, hit, live, op):
        base = super().loss(output, y, actor, hit, live, op)
        if self.key == "factor":
            return base
        _, event, amount, dead = output
        start, final = actor[..., 3:].float().unbind(-1)
        hp = start * (1 - dead) * (1 - event.sigmoid() * amount.sigmoid())
        error = (hp - final) * live / 100
        net = error[..., :5].sum(-1) - error[..., 5:].sum(-1)
        return base + 1.5 * net.square().mean(1).sum()


def main():
    jobs = [(s, k) for s in SPLIT for k in (("factor", "balance") if s == "strict" else ("factor",))]
    ids = iter(jobs)

    def keep(t, v, p):
        s, k = next(ids)
        if k == "factor":
            result = save(t, v, p)
            with np.load(prior(s, k)) as f:
                assert set(f.files) == set(result)
                for name, a in result.items():
                    np.testing.assert_array_equal(f[name], a)
        return compact(t, v, p)

    run(path, lambda s: tuple(k for tag, k in jobs if tag == s), setup, parent, Direction, keep, future, 1695)
    assert list(ids) == []


if __name__ == "__main__":
    main()
