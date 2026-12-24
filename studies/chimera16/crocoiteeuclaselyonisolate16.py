"""Hold the two averaged lateral features fixed in dimension while swapping which player owns each."""

import numpy as np
from crocoiteeuclaselyonrace16 import data, designs, grid, path, pop, race, read, weave
from crocoiteeuclaseoxfordpool16 import sat


def main():
    b, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    e, h, idx, alt, ids = grid(a, f)
    reads = a["i"][e]
    eligible = a["yes"][reads] & (a["victim"][reads] == a["v"][e]) & (a["actor"][reads] == a["u"][e])
    y = a["responder"][reads[h]] == a["u"][idx]
    out = {}
    x = next(q for name, q in designs(a, f, e[h], idx, alt, ids) if name == "view")
    probe = read("peek", path)
    line = probe["line"]
    free = probe["free"]
    other = read("field", sat)["other"][idx]

    def reverse(j):
        return ids[a["i"][j], a["v"][j], a["u"][j]]

    helper = line.mean((1, 2))
    killer = (free & ~line).mean((1, 2))
    width = free.mean((1, 2))
    op = helper[idx]
    shut = killer[reverse(idx)]
    for tag, left, right in [
        ("openonly", op, op * 0),
        ("hideonly", shut * 0, shut),
        ("rotateboth", op[alt], shut[alt]),
        ("rotateopen", op[alt], shut),
        ("rotatehide", op, shut[alt]),
        ("switch", helper[other], killer[reverse(other)]),
        ("free", width[idx], width[reverse(idx)]),
        ("inverted", helper[reverse(idx)], killer[idx]),
    ]:
        for k, q in race(b, a, np.c_[x, left, right], h, reads, eligible, y, True):
            out[k + tag] = q.astype("f")
        print(tag, flush=True)
    np.savez(path("isolate"), **out)


if __name__ == "__main__":
    main()
