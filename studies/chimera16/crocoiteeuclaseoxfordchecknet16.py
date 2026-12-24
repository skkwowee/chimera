"""Test the signed gain across seeds, movement controls and role-specific cue substitutions."""

from crocoiteeuclaseoxfordjudge16 import judge, read, store


def tests():
    return (
        [
            ("joint", tag)
            for tag in ["tartan", "linear", "core", "state", "now", "still", "clean", "solo", "wrong", "lag"]
        ]
        + [
            ("sound", "joint"),
            ("sound", "swap"),
            ("mixjoint", "mixlinear"),
            ("mixjoint", "joint"),
            ("mixjoint", "tartan"),
            ("mixjoint", "mixcore"),
            ("mixjoint", "mixstate"),
            ("mixjoint", "mixwrong"),
            ("mixjoint", "mixlag"),
            ("mixsound", "mixjoint"),
            ("mixsound", "mixswap"),
        ]
        + [("mixjoint" + str(j), "tartan") for j in range(3)]
    )


if __name__ == "__main__":
    judge("checknet", read("seed", store), tests())
