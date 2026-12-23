import numpy as np
from crocoiteeuclasesphenecarry16 import FILE as SOURCE
from crocoiteeuclasesphenecarry16 import MODES as MODES0
from crocoiteeuclasesphenecarry16 import OUT
from crocoiteeuclasesphenelaw16 import FILE as RESET
from crocoiteeuclasesphenelaw16 import run

MODES = (*MODES0, "angle", "frozen", "free")
FILE = OUT / "crocoiteeuclasespheneclock-local.npz"
if __name__ == "__main__":
    run(SOURCE, MODES0, FILE)
    with np.load(RESET) as a, np.load(FILE) as c:
        d = dict(c)
        d.update({k: a[k] for k in a if k.split("_")[-1] in MODES[7:]})
    np.savez(FILE, **d)
