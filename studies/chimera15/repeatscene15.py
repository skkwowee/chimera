"""Fresh-seed comparison of movement, activity and shuffled player supervision."""

from scene15 import check, main

MODES = ("marginal", "marginalstatus", "shuffle", "noaux", "joint", "independent")
SEEDS = (2515, 2615, 2715)

if __name__ == "__main__":
    check()
    main("repeatscene", MODES, SEEDS)
