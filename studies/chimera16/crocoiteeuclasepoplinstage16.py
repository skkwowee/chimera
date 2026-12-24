"""Compare staged damage, next victim, and exact source under paired motion controls."""

from crocoiteeuclasepoplinscore16 import assess, read, store


def main():
    z = read("fit", store)
    f = read("field", store)
    seq = read("sequence", store)
    for tag, index in [("early", 0), ("late", 1), ("victim", 2)]:
        preds = {k: q[:, index] for k, q in seq.items()}
        tests = [("linedrift", "now")]
        if tag == "late":
            preds.update({k + "single": v[:, 0] for k, v in z.items()})
            tests.extend([("linedrift", "linedriftsingle"), ("now", "nowsingle")])
        assess("stage" + tag, preds, f["y"][:, [0, 1, 3][index]].astype(float), tests)


if __name__ == "__main__":
    main()
