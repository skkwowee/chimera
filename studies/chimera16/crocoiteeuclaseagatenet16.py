from crocoiteeuclaseagateroute16 import FILE as ROUTE
from crocoiteeuclasesphenenet16 import OUT, train

FILE = OUT / "crocoiteeuclaseagatenet-local.npz"
MODES = ("angle", "fast", "slow", "stale", "reverse", "rotate", "later", "early", "late")
if __name__ == "__main__":
    train(FILE, MODES, ROUTE)
