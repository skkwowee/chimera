"""Test position and responder readiness with matched input widths."""

import numpy as np
from crocoiteeuclaselyonnet16 import CORE, fit, path, read


def main():
    z = read("cover", path)
    plans = []
    for tag, key in [
        ("omit", "ready"),
        ("shape", "ready"),
        ("ready", "ready"),
        ("fake", "fake"),
        ("lag", "lagged"),
        ("signal", "ready"),
        ("swap", "ready"),
    ]:
        z[tag + "shape"] = z["shape"] if tag != "omit" else np.zeros_like(z["shape"])
        z[tag + "view"] = z[key] if tag not in ("omit", "shape") else np.zeros_like(z[key])
        z[tag + "cue"] = (
            z["signal"] if tag == "signal" else z["incorrect"] if tag == "swap" else np.zeros_like(z["signal"])
        )
        plans.append((tag, 0.35, 0.5, CORE + " " + tag + "shape " + tag + "view " + tag + "cue"))
    fit("team", plans, z)


if __name__ == "__main__":
    main()
