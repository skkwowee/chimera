"""Single-seed screening against matched motion controls."""

from crocoiteeuclasenimesjudge16 import judge

if __name__ == "__main__":
    judge(
        "ablate",
        "audit",
        [("mixbase", "mix" + t) for t in ["open", "hide", "free", "still", "lag", "wrong", "state"]]
        + [("mix" + t, "oxford") for t in ["base", "open", "hide", "free", "still", "lag", "wrong", "state"]],
    )
