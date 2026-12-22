"""Chrysoberyl. Can the direct model recover the exclusion effect?

Post hoc held-development diagnostic. Condition both direct heads on
having an event. Multiply the second edge by the probability neither
player is the predicted first victim. Renormalize and compare at the
same second-event forecast as Cassiterite Chain. Check equivalent
changes using a teammate's death risk or the killer's identity. No
realized participant or time enters a forecast. A direct head may
already reflect the impossibility of a victim acting again.
"""

import numpy as np
import pandas as pd
from cassiteritenext16 import event, path
from chrysoberylscore16 import conditional
from gapfresh16 import rotate
from lazulitescore16 import OUT, SPLIT, brier, parts, read, record, setup


def main():
    _, b, u, fr, use = setup()
    y = event(b)["y"][..., 0]
    edge = np.arange(50)
    i = edge // 5
    j = edge % 5 + 5 * (i < 5)
    peer = rotate(b["live"])
    rows = []
    for s in SPLIT:
        q = read(b, s, "chain", path)
        direct = read(b, s, "direct", path)
        shooter, victim, _ = parts(conditional(direct[..., 9], b))
        base = conditional(direct[..., 10], b)
        rate = q[..., 1].sum(1, keepdims=True)

        def metrics(p, rate=rate):
            d = p * rate - y
            a, v, t = parts(d)
            return dict(pair=brier(d), shooter=brier(a), victim=brier(v), side=brier(t))

        def adjust(a, base=base, metrics=metrics):
            return metrics(conditional(base * (1 - a[:, i] - a[:, j]).clip(0), b))

        tests = dict(
            plain=metrics(base),
            chain=metrics(conditional(q[..., 1], b)),
            killer=adjust(shooter),
            wrong=adjust(np.take_along_axis(victim, peer, 1)),
            chain_risk=adjust(parts(conditional(q[..., 0], b))[1]),
        )
        record(rows, s, fr, use, adjust(victim), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "chrysoberylmask.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='pair' and ref=='plain'").to_string(index=False))


if __name__ == "__main__":
    main()
