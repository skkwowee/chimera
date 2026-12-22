"""Jasmine. Verify survivor and damage integration by enumerating
all possible joint death states on CPU, with asymmetric probabilities
in each fold and slot. Test damage history and direct paths."""

import numpy as np
import torch
from jasminenet16 import BITS, STATES
from jasminepath16 import Path
from jasminescore16 import score
from scipy.special import softmax


class Probe(Path):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.bits = torch.tensor(BITS)
        self.key = "route"
        self.transition = torch.randn(2, 1, 1, 1, 11, 11, dtype=torch.float64)

    def conditional(self):
        return self.transition


def main():
    torch.manual_seed(42)
    net = Probe()

    def rand(*s):
        return torch.randn(2, 2, *s, dtype=torch.float64)

    death = rand(1024) * 2
    logit, coef, context = [rand(10, 1, 5, 2) for _ in range(3)]
    attack = rand(10, 1, 11)
    live = torch.ones(2, 2, 10, dtype=torch.bool)
    args = ((death, rand()), logit, coef, context), attack
    for mode in ("route", "side"):
        net.key = mode
        packed = net.predict(args, None, live, None).numpy()
        for fold, clock in np.ndindex(2, 2):
            prob = softmax(death[fold, clock].numpy())
            pred = packed[fold, clock, 1024:-1].reshape(10, 32, 11)
            for v in range(10):
                # Enumerate each of the 1024 full roster outcomes.
                start = 5 if v < 5 else 0
                gone = STATES[:, start : start + 5]
                mask = (gone @ (1 << np.arange(4, -1, -1))).astype(int)
                on = prob * STATES[:, v]
                q = np.zeros((1024, 11))
                idx = fold, clock, v, 0
                for k in range(10):
                    j = k % 5
                    dead = gone[:, j]
                    selected = (*idx, j, k // 5)
                    q[:, k] = (
                        float(logit[selected])
                        + dead * float(coef[selected])
                        + (gone.sum(1) - dead) * float(context[selected])
                    )
                if mode == "route":
                    p = np.zeros_like(q)
                    bias = net.transition[fold, 0, 0, 0].numpy()
                    for h, mass in enumerate(softmax(attack[idx].numpy())):
                        p += mass * softmax(q + bias[h], axis=1)
                else:
                    p = softmax(q, axis=1)
                joint = np.zeros((32, 11))
                np.add.at(joint, mask, on[:, None] * p)
                np.testing.assert_allclose(pred[v], joint, atol=1.0e-12)
                y = np.arange(353)
                explicit = np.append(joint.ravel(), 1 - joint.sum())
                target = ((explicit - np.eye(353)) ** 2).sum(1)
                np.testing.assert_allclose(score(np.broadcast_to(pred[v], (353, 32, 11)), y), target, atol=1.0e-12)
        print(mode, "OK")


if __name__ == "__main__":
    main()
