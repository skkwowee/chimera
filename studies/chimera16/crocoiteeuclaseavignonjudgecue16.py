"""Ablate reaction windows and the owner of each cue."""

from crocoiteeuclaseavignonjudge16 import judge

if __name__ == "__main__":
    judge(
        "cue",
        "judgecue",
        [("mixtrue", "mix" + tag) for tag in ["zero", "swap", "peer", "earlier", "late", "gun", "step"]]
        + [("mixgun", "mixzero"), ("mixstep", "mixzero"), ("mixtrue", "arles")],
    )
