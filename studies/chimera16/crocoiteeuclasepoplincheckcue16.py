"""Supplementary slot, timing and team comparisons."""

from crocoiteeuclasepoplinscore16 import assess, read, store


def main():
    z = {k: q[:, 0] for k, q in read("fit", store).items()}
    z.update(read("extra", store))
    tests = [("linedrift", "lag"), ("linedrift", "reverse"), ("cue", "fake")] + [
        (key, "now") for key in ["cue", "assist", "past"]
    ]
    assess("checkcue", z, read("field", store)["y"][:, 1].astype(float), tests)


if __name__ == "__main__":
    main()
