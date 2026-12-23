from crocoiteeuclasesphenenet16 import OUT, train
from crocoiteeuclasesphenepulse16 import FILE as PULSE

FILE = OUT / "crocoiteeuclasesphenereact-local.npz"
MODES = ("angle", "turn", "react", "steps", "fire", "hurt", "sight", "move", "old")
if __name__ == "__main__":
    train(FILE, MODES, PULSE)
