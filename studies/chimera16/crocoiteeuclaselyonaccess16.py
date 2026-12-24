"""Audit static lateral options against same-player and alternative-player views."""

from crocoiteeuclaselyonwho16 import main


def tests():
    return [(k, "view") for k in ["space", "wide", "short", "long", "exit", "average", "cross", "velocity"]] + [
        ("wide", "space"),
        ("wide", "other"),
        ("wide", "swap"),
        ("velocity", "wide"),
        ("velocity", "old"),
        ("velocity", "rotated"),
        ("cross", "wide"),
        ("cross", "calico"),
        ("average", "calico"),
    ]


if __name__ == "__main__":
    main(tests, "corner")
