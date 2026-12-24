"""Ablate without changing layer shapes."""

from crocoiteeuclasenimesjudge16 import judge

if __name__ == "__main__":
    judge(
        "seed",
        "check",
        [(tag + "50", "oxford") for tag in ["main", "mixmain", "mixwrong", "mixnone"]]
        + [("mixmain50", "mixnone50"), ("mixmain50", "mixwrong50")],
    )
