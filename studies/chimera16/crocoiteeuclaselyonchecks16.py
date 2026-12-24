"""Decompose lateral access versus escape controls."""

from crocoiteeuclaselyonwho16 import main


def tests():
    return [
        ("average", k)
        for k in ["openonly", "hideonly", "rotateboth", "rotateopen", "rotatehide", "switch", "free", "inverted"]
    ] + [(k, "view") for k in ["openonly", "hideonly", "free", "rotateboth"]]


if __name__ == "__main__":
    main(tests, "isolate")
