"""Separate recent shots from pre-kill aim in immediate trades. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldbroad16 import OUT, core, development
from worldemission16 import signals
from worldpretrade16 import main as run


def main():
    stats = []

    def extension(split, row, p, q, tick, after, designs, istrade, early, second, unique, total, cache, assess):
        if "shots" not in cache:
            d = development()[0]
            r = core()["r"]
            events = []
            for offset in (17, 33):
                cue, avail = signals(d, {"tick": tick - offset}, r)
                events.append(cue)
            cache["shots"] = events
            cache["avail"] = avail
        assert cache["avail"][unique].all()
        recent, older = cache["shots"]
        aim = designs["one"][:, -14]
        before = designs["prior"][:, -14]
        angle = designs["one"][:, -15] * 100
        np.testing.assert_allclose(aim, np.exp(-angle / 15), atol=1e-6)
        fired = recent[row, p, 0]
        damage = cache["history"][0][:, 1:].any(1)
        for cutoff in [3, 5, 10]:
            aligned = (angle <= cutoff) & fired
            group = np.where(
                total(damage & istrade) > 0,
                "damage",
                np.where(
                    total(aligned & istrade) > 0, "aligned", np.where(total(fired & istrade) > 0, "other_fire", "quiet")
                ),
            )
            for name in ["damage", "aligned", "other_fire", "quiet"]:
                a = unique[group[unique] == name]
                event = istrade & early
                stats.append(
                    dict(
                        split=split,
                        angle=cutoff,
                        group=name,
                        rounds=len(a),
                        early=total(event)[a].sum(),
                        late=total(istrade & second & ~early)[a].sum(),
                        finisher_fired=total(event & fired)[a].sum(),
                        finisher_aligned=total(event & aligned)[a].sum(),
                        aligned_no_damage=total(event & aligned & ~damage)[a].sum(),
                    )
                )
        peer = rotate(after)
        prev = cache["history"][0][:, 1:]
        prior = np.c_[cache["flash"], prev, prev * istrade[:, None]]
        assess("prior", prior)

        def features(source, actor):
            shot = source[row, actor, 0]
            return np.c_[shot, shot * aim, shot * before]

        cues = features(recent, p)
        past = np.c_[aim, before]
        z = np.c_[prior, past]
        steps = recent[row, p, 1]
        assess("aim", z)
        assess("shot", np.c_[z, cues[:, 0]])
        assess("fire", np.c_[z, cues])
        assess("older", np.c_[z, features(older, p)])
        assess("peer", np.c_[z, features(recent, peer[row, p])])
        assess("steps", np.c_[z, cues, steps, steps * aim])
        return [("fire", key) for key in ["flash", "full", "prior", "aim", "shot", "older", "peer", "steps"]] + [
            ("aim", "prior")
        ]

    run(extension, "worldfiretrade16")
    pd.DataFrame(stats).to_csv(OUT / "worldfiretrade16_activity.csv", index=False)


if __name__ == "__main__":
    main()
