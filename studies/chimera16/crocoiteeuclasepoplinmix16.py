"""Exchange only early survival, delayed encounter mass, or conditional slot shares."""

import numpy as np
from crocoiteeuclasepoplinscore16 import assess, read, store


def main():
    z = read("sequence", store)
    f = read("field", store)
    h = f["h"]
    out = {}
    for name, q in z.items():
        if not name.endswith("_now"):
            continue
        k = name[:-3]
        p = z[k + "linedrift"]

        def total(v, h=h):
            return np.bincount(h, v)[h]

        a = 1 - total(p[:, 0])
        b = 1 - total(q[:, 0])
        out[k + "both"] = p[:, 1]
        out[k + "base"] = q[:, 1]
        out[k + "early"] = q[:, 1] / b * a
        out[k + "late"] = p[:, 1] / a * b
        out[k + "shares"] = p[:, 1] / total(p[:, 1]) * total(q[:, 1])
        out[k + "timing"] = q[:, 1] / total(q[:, 1]) * total(p[:, 1])
    tests = [(tag, "base") for tag in ["early", "late", "shares", "timing", "both"]] + [
        ("both", "timing"),
        ("both", "late"),
    ]
    assess("mix", out, f["y"][:, 1].astype(float), tests)


if __name__ == "__main__":
    main()
