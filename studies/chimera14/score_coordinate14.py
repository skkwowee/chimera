"""Development comparisons across coordinate frames and map indicators."""

import numpy as np
from features14 import ROOT
from phase14 import compare
from slices14 import slices


def pairs():
    for base, suffix, epoch in [
        ("activityNow", "Now", 12),
        ("rankPool", "Pool", 12),
        ("activityStrong", "Strong", 8),
    ]:

        def checkpoint(name, step=epoch):
            return f"{name}-e{step}-n3"

        global_map = checkpoint(base)
        global_only = checkpoint("noMap" + suffix)
        local_map = checkpoint("localMap" + suffix)
        local_only = checkpoint("relative" + suffix)
        yield global_map, global_only
        yield local_map, local_only
        yield global_map, local_map
        yield global_only, local_only
    yield "tree-activeW-7-180", "tree-neutralW-7-180"
    yield "tree-neutralW-7-180", "tree-localW-7-180"


if __name__ == "__main__":
    masks = slices(np.load(ROOT / "history.npy", mmap_mode="r"))
    table = compare(list(pairs()), {k: masks[k] for k in ("all", "full_rosters", "uneven")}, "coordinate.csv")
    assert len(table) == 126
    print(table.loc[table.phase == "all", ["task", "baseline", "variant", "gain", "improved"]].to_string(index=False))
