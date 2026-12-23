"""Matched ray and direction histories with elapsed detonation-time alternatives."""

import numpy as np
from crocoiteeuclasequilldata16 import events
from crocoiteeuclasereedturn16 import angles, overlay, rotate
from crocoiteeuclasesablenet16 import load, local, path


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("data")) as f:
        d = dict(f)
    s = b["s"]
    live = a["live"]
    row = np.arange(len(s))[:, None]
    rot = rotate(live)
    i = np.arange(10)
    opp = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)
    ally = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 == i // 5) & (i[:, None] != i)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    out = {}
    for h in (0, 16, 32):
        k = str(h) + "_"
        at = np.searchsorted(z["off"], h)
        prev = np.searchsorted(z["off"], h - 16)
        x = z["x"][s, at]
        before = z["x"][s, prev]
        assert z["off"][prev] == h - 16 and z["hs"][prev - 1] == h - 16
        ray = z["view"][s, at - 1] & opp
        first = z["view"][s, prev - 1] & opp
        align = angles(x, x[:, :, 3:5])
        gain = (align - angles(x, before[:, :, 3:5])).clip(0, 1)
        near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 700) * opp
        amount = d[k + "remain"]
        dose = (amount / 2).clip(0, 1)
        team = ally | (np.eye(10, dtype=bool)[None] & live[:, :, None])
        avg = (team @ dose[:, :, None])[:, :, 0] / team.sum(2).clip(1)
        lag = (d[str(h - 32) + "_remain"] / 2).clip(0, 1)
        base = a[k + "base"]
        for tag, value in dict(
            raw=d[k + "report"] > 0,
            none=np.zeros_like(dose),
            timed=amount > 0,
            strong=amount > 2,
            dose=dose,
            lag=lag,
            rotate=dose[row, rot],
            team=avg,
            flag=dose,
        ).items():
            visible = 1.0 - value[:, :, None] if tag != "flag" else np.ones((*value.shape, 1))
            aim = align * ray * visible
            v = overlay(x, aim, live, base)
            v[:, :, 6] = value * live
            if tag == "raw":
                np.testing.assert_allclose(v, base, atol=1e-6)
            out[k + tag] = v.astype("f")
            if tag in ("raw", "none", "dose", "rotate"):
                shift = gain * visible
                parts = []
                for m in (shift * ray, shift * first, shift * near, shift * ray * (~first)):
                    parts.extend([m.max(1), m.max(2)])
                out[k + tag + "motion"] = np.dstack([v, *parts]).astype("f")
                if tag == "dose":
                    rival = (aim.transpose(0, 2, 1) + 0.25 * near + 0.5 * aim).argmax(2)
                    help = (shift * ray).transpose(0, 2, 1)[row, rival]
                    opposing = aim.transpose(0, 2, 1).max(2)
                    cover = (help * ally).max(2)
                    parts.extend([cover, cover * opposing])
                    for event in ("shot", "step", "give"):
                        flag = count(event, h - 32, h - 16) > 0
                        threat = near * flag[:, None, :]
                        parts.extend([threat.max(2), (threat * shift).max(2), (threat * shift * ray).max(1)])
                    src = d[k + "source"]
                    fresh = (d[k + "age"] <= 32) & (amount > 0)
                    friendly = (src >= 0) & (src // 5 == i // 5)
                    parts.extend(
                        [
                            fresh,
                            dose * friendly,
                            dose * (src >= 0) * ~friendly,
                            (d[str(h - 16) + "_remain"] > 0) & (amount == 0),
                        ]
                    )
                    out[k + "response"] = np.dstack([v, *parts]).astype("f")
        print(h)
    np.savez(local("flash"), **out)


if __name__ == "__main__":
    main()
