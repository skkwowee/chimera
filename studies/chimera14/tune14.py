"""Development round two. Explore round length weighting and competing objectives."""

from joint14 import main

STAGES = (2, 3, 4, 6, 10, 16, 22)
RECIPES = {
    "snapHalf": dict(kind="snapshot", exponent=0.5),
    "snapFull": dict(kind="snapshot", exponent=1.0),
    "swingHalf": dict(kind="joint", exponent=0.5, direction_weight=0.35),
    "near": dict(kind="joint", exponent=1.0, win_weight=0.25),
    "swingFull": dict(kind="joint", exponent=1.0, direction_weight=0.2),
    "swingHigh": dict(kind="joint", direction_weight=0.65, decay=0.1),
    "long": dict(kind="joint", exponent=1.25, lr=0.001, decay=0.1),
}

if __name__ == "__main__":
    main(RECIPES, "tune", STAGES)
