from crocoiteeuclasesphenelaw16 import run
from crocoiteeuclasesphenereact16 import FILE as NET
from crocoiteeuclasesphenereact16 import MODES, OUT, PULSE

FILE = OUT / "crocoiteeuclasespheneapply-local.npz"
if __name__ == "__main__":
    run(NET, MODES, FILE, PULSE)
