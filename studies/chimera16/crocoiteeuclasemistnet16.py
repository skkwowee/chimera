"""Fold-local player-level hazards, with exact timing windows and reply endpoint."""

import numpy as np
from crocoiteeuclaselarchnet16 import SPLITS, fit, torch
from crocoiteeuclasemistdata16 import FILE as DATA
from crocoiteeuclasemistdata16 import OUT, load

FILE = OUT / "crocoiteeuclasemistnet-local.npz"


def designs(a):
    base = a["base"]
    view = np.c_[base, a["view"]]
    move = np.c_[view, a["motion"]]
    cue = np.c_[move, a["cue"]]
    support = np.c_[cue, a["support"]]
    events = np.c_[support, a["shot"], a["damage"], a["step"]]
    return dict(
        base=base,
        view=view,
        dry=np.c_[base, a["dry"]],
        stale=np.c_[base, a["stale"]],
        move=move,
        cue=cue,
        support=support,
        wrong=np.c_[cue, a["wrong"]],
        prior=np.c_[cue, a["prior"]],
        shot=np.c_[support, a["shot"]],
        peer=np.c_[support, a["peer"]],
        old=np.c_[support, a["old"]],
        events=events,
        full=np.c_[events, a["terms"]],
    )


def labels(a):
    lag = a["lag"]
    return dict(death=lag <= 128, early=lag <= 64, late=(lag > 64) & (lag <= 128), reply=a["reply"])


def main():
    b, z, _, _ = load()
    with np.load(DATA) as f:
        a = dict(f)
    q = a["q"]
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        for key, y in labels(a).items():
            for name, x in designs(a).items():
                if key != "death" and name not in ("view", "cue", "support", "wrong", "full"):
                    continue
                out[split + "_" + key + "_" + name] = fit(
                    x[:, None],
                    np.ones((len(q), 1), bool),
                    y[:, None],
                    tr,
                    te,
                    penalty=8,
                    independent=True,
                    iterations=30,
                    limit=1.25,
                )[:, 0]
            print(split, key, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
