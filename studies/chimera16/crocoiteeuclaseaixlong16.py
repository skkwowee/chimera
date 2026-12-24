"""Check persistence at a one-second endpoint."""

from crocoiteeuclaseaixfit16 import models, run

if __name__ == "__main__":
    run("long", models(), ticks=60)
