"""Compare collapsed timing with the original matched multi-seed forecasts."""

from crocoiteeuclaseavignonjudge16 import cache, judge, read

if __name__ == "__main__":
    judge(
        "flat",
        "testflat",
        [("mixflat", tag) for tag in ["arles", "cant", "mixgun", "mixstep", "mixswap", "mixzero", "mixcue100"]]
        + [("mixgun", "mixzero"), ("mixstep", "mixzero")],
        extra={k: x for k, x in read("seed", cache).items() if k.endswith("cue100")},
    )
