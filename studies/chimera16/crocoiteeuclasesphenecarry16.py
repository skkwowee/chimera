from crocoiteeuclasesphenenet16 import OUT, train

FILE = OUT / "crocoiteeuclasesphenecarry-local.npz"
MODES = tuple("carry" + m for m in ("frozen", "role", "angle", "wrong", "free", "early", "late"))
if __name__ == "__main__":
    train(FILE, MODES)
