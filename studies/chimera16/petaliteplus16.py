"""Petalite. Do report assignments survive richer observer inputs?

After seeing a friendly step-assignment gain, append listener summaries
to the full spectator hazard model. Also give the opponent encoder
those same summaries. Refit matched-width fresh, reassigned-step and
feature-blank variants. Primary exploratory first late unassisted error.
The visual and pulse features of Race remain in all fits. Development.
"""

import numpy as np
from gapfresh16 import rotate
from petaliteear16 import history
from petalitenet16 import OUT, Pair, decode, inputs, objective, run, target, tensor, torch

MAIN = ("plus", "wrong")
TEST = ("zero", "old", "gun", "step")


def path(s, k):
    return OUT / f"petaliteplus-{s}-{k}-local.npz"


def design(z, b, k):
    if "audio" not in z:
        z["audio"] = history(z, b)[1]
        z["base"] = inputs(z, b, "race")
    x, e = z["base"]
    n = len(x)
    fields = []
    for i, (current, prior) in enumerate(z["audio"]):
        field = prior if k == "old" else current
        if k == "wrong" and i == 0:
            field = field[np.arange(n)[:, None], rotate(b["live"])]
        if k == "zero" or (k == "step" and i == 1) or (k == "gun" and i == 0):
            field = field * 0
        fields.append(field)
    a = np.concatenate(fields, -1) * b["live"][..., None]
    v = tensor(a.reshape(n, 2, 5, -1).astype("f"))
    peer = v.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1)
    return torch.cat([x, v], -1), torch.cat([e[..., :-1], peer, e[..., -1:]], -1)


def output(b, s, k, q):
    np.savez(path(s, k), u=b["u"], pred=np.rint(q[..., :8] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Pair, target, objective, decode, MAIN, TEST, design, output)
