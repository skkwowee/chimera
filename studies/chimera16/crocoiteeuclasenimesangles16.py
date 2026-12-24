"""Compare probes at the two angular offsets."""

from crocoiteeuclasenimesjudge16 import judge

if __name__ == "__main__":
    judge(
        "fan",
        "angles",
        [("mixfan", "mixbase"), ("mixdiagonal", "mixbase"), ("mixfan", "mixdiagonal"), ("mixfan", "oxford")],
    )
