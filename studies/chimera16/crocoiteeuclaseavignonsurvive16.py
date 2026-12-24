"""Compare at-risk time heads to a single end-of-horizon loss."""

from crocoiteeuclaseavignonjudge16 import judge

if __name__ == "__main__":
    judge(
        "hazard",
        "survive",
        [(prefix + tag, prefix + "single") for tag in ["two", "four", "even"] for prefix in ["", "mix"]]
        + [("mix" + tag, "arles") for tag in ["single", "two", "four", "even"]],
    )
