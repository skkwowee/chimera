"""Petalite. Test anonymous cue ownership under friendly telemetry.

Score late exposure for all players with a living teammate. The
quiet subset additionally masks current estimated enemy screens,
own shots in the past half second, and HP loss since the trigger.
Include every qualifying clock even if no future gunfire occurs.
Series intervals on fixed development predictions.
"""

import numpy as np
import pandas as pd
from benitoiteall16 import RAYS, pulses
from petaliteear16 import TEST, history, path
from petalitescore16 import OUT, SPLIT, read, record, score, setup


def main():
    z, b, u, frame, use = setup()
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(z["tick"], f["tick"])
        z["matrix"] = f["rays"]
    x, nodes, eye = history(z, b)
    fire = pulses(z)[u, :, 0][np.arange(len(u))[:, None], z["order"][u]]
    quiet = b["eligible"] & ~eye & ~fire & (x[:, 3, :, 5] == x[:, 7, :, 5])
    cue = quiet & (nodes[0][0][..., 0] > 0)
    print(quiet.sum(), cue.sum(), flush=True)

    def errors(p, index=4):
        out = score(b, p[..., :8]) if index == 4 else {}
        loss = (p[..., index] - b["y"][..., 4]) ** 2
        out.update(late_alone=(loss * b["eligible"]).sum(1), quiet=(loss * quiet).sum(1), cue=(loss * cue).sum(1))
        return out

    rows = []
    for s in SPLIT:
        p = read(u, s, "ears", path)
        tests = dict(head=errors(p, 8), spectator=errors(read(u, s, "race")))
        for k in ("wrong", "mute") + (TEST if s == "strict" else ()):
            tests[k] = errors(read(u, s, k, path), 8 if k == "direct" else 4)
        record(rows, s, frame, use, errors(p), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "petaliteaudit.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='late_alone' and ref=='wrong'").to_string(index=False))


if __name__ == "__main__":
    main()
