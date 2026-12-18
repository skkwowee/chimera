"""Is matched contact context useful beyond generic deaths and possible sight?"""

import numpy as np
from contactorder16 import builder as contact
from contactorder16 import evaluate
from history16 import OUT
from orderparts16 import main


def builder(h, state, full):
    features = contact(h, state, full)
    common = features["common"]
    base = common[:, :-16]
    live = h[:, -9:, :, 5] > 0
    side = np.arange(10) // 5
    v = np.load(OUT / "pastview-local.npz")["possible"]
    v &= live[:, :, :, None] & live[:, :, None, :] & (side[:, None] != side)
    dead = live[:, :-1] & ~live[:, 1:]

    def summary(flag):
        arr = flag.reshape(len(h), flag.shape[1], 2, 5).sum(3)
        return np.c_[arr.sum(1) / 5, (arr * np.exp(np.arange(1 - arr.shape[1], 1) / 2)[None, :, None]).max(1)]

    losses = np.c_[base, summary(dead)]
    history = np.c_[losses, summary(v.any(2)), summary(v.any(3))]
    return dict(
        losses=losses,
        history=history,
        context=np.c_[history, common[:, -16:]],
        response=np.c_[history, features["actual"][:, -20:]],
        quiet=np.c_[history, features["quiet"][:, -20:]],
    )


if __name__ == "__main__":
    main(builder, "contactpast")
    evaluate(
        "contactpast",
        [
            ("counts", "losses"),
            ("losses", "history"),
            ("history", "context"),
            ("context", "response"),
            ("quiet", "response"),
            ("counts", "history"),
            ("counts", "context"),
        ],
    )
