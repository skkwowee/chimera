"""Compare event accuracy, casualty and round transfer across paired cue controls."""

from crocoiteeuclaseavignonjudge16 import judge

if __name__ == "__main__":
    tests = []
    for t in ["60", "100"]:
        tests.extend([("mixcue" + t, "mix" + tag + t) for tag in ["none", "swap", "single"]])
        tests.extend([(tag + t, "arles") for tag in ["cue", "mixcue", "mixnone", "mixswap", "mixsingle"]])
    tests.extend([("mixcue100", "cant"), ("mixcue60", "cant")])
    judge("seed", "check", tests)
