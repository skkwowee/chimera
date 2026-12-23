"""Shared per-pair hazards for both sides at exposed kill landmarks."""

import numpy as np
from crocoiteeuclaseflanknet16 import fit, torch
from crocoiteeuclasejaderole16 import SPLITS
from crocoiteeuclaselarchdata16 import FILE as DATA
from crocoiteeuclaselarchdata16 import OUT, load

FILE = OUT / "crocoiteeuclaselarchnet-local.npz"


def designs(a):
    base = a["base"]
    support = a["full"]
    full = np.c_[base, support]
    motion = np.c_[full, a["move"]]
    return dict(
        base=base,
        near=np.c_[base, support[:, 0]],
        aim=np.c_[base, support[:, :3]],
        full=full,
        wrong=np.c_[base, a["wrong"]],
        stale=np.c_[base, a["stale"]],
        dry=np.c_[a["wall"], a["dry"]],
        move=motion,
        rotate=np.c_[full, a["move_wrong"]],
        cue=np.c_[motion, a["recent"]],
        old=np.c_[motion, a["old"]],
        peer=np.c_[motion, a["recent_wrong"]],
    )


def labels(a):
    return dict(cover=a["cover"], hurt=a["incoming"] <= 128, death=a["down"] <= 128)


def main():
    b, z, d, plan = load()
    with np.load(DATA) as f:
        a = dict(f)
    q = a["q"]
    x = designs(a)
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        for target, y in labels(a).items():
            for key, v in x.items():
                if target == "death" and key in ("near", "aim", "rotate", "peer", "old"):
                    continue
                out[split + "_" + target + "_" + key] = fit(
                    v[:, None],
                    np.ones((len(q), 1), bool),
                    y[:, None],
                    tr,
                    te,
                    penalty=8,
                    independent=True,
                    iterations=30,
                    limit=1.25,
                )[:, 0]
            print(split, target, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
