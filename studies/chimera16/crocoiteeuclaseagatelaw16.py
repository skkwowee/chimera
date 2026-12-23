from crocoiteeuclaseagatenet16 import FILE as NET
from crocoiteeuclaseagatenet16 import MODES, OUT, ROUTE
from crocoiteeuclasesphenelaw16 import run

FILE = OUT / "crocoiteeuclaseagatelaw-local.npz"
if __name__ == "__main__":
    run(NET, MODES, FILE, ROUTE)
