"""Does translation add to gaze history?"""

from crocoiteeuclaseaixwho16 import main

if __name__ == "__main__":
    main(
        "split",
        "control",
        [("both", tag) for tag in ["gaze", "walk", "old", "fakewalk", "fakegaze", "speed", "still"]]
        + [("walk", "still"), ("gaze", "still")],
    )
