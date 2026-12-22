"""Foxglove. Enforce the known speed gate inside the movement law.

At the kill, actors below 120 u/s cannot continue or redirect a fast
entry. Actors above that threshold cannot be labelled as starting at
low speed. Give the gate to both networks, exclude invalid classes
during training and inference, then measure the value of additional
kinematics. Architecture, features and seeds follow foxglovenet16.
"""

from foxglovenet16 import OUT, Motion, inputs, run

MAIN = ("gated", "basic")


def path(s, key):
    return OUT / f"foxglovemask-{s}-{key}-local.npz"


def make(z, key):
    x, *tail = inputs(z, key)
    if key == "basic":
        gate = x[..., -2].clone()
        x[..., -16:] = 0
        x[..., -2] = gate
    return x, *tail


class Gate(Motion):
    def forward(self, x, e, z, live, op, offset):
        act, *tail = super().forward(x, e, z, live, op, offset)
        # Fold standardization preserves the sign of a binary gate.
        drive = x[..., -2] > 0
        act = act.clone()
        act[..., 1:3] = act[..., 1:3].masked_fill(~drive[..., None], -1e4)
        act[..., 3] = act[..., 3].masked_fill(drive, -1e4)
        return act, *tail


if __name__ == "__main__":
    run(MAIN, (), Gate, path, make)
