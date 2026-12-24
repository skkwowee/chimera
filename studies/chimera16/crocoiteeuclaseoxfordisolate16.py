"""Identify which player-state measurements affect duel direction and margin."""

from crocoiteeuclaseoxfordjudge16 import judge, read, store


def tests():
    return [
        (prefix + "joint", prefix + key)
        for prefix in ["", "mix"]
        for key in ["resources", "gear", "hp", "precision", "stance", "facing", "geometry", "old", "other"]
    ]


if __name__ == "__main__":
    models = read("strip", store)
    models.update(read("seed", store))
    judge("isolate", models, tests())
