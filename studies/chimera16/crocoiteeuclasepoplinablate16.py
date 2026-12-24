"""Support versus proximity and wrong-role allocation."""

from crocoiteeuclasepoplinscore16 import assess, read, store


def main():
    z = {k: q[:, 0] for k, q in read("fit", store).items()}
    z.update(read("extra", store))
    z.update(read("cover", store))
    tests = [
        ("group", "now"),
        ("range", "now"),
        ("assist", "range"),
        ("both", "rayrange"),
        ("both", "wrong"),
        ("rayrange", "range"),
        ("both", "linedrift"),
        ("both", "assist"),
        ("all", "both"),
    ]
    assess("ablate", z, read("field", store)["y"][:, 1].astype(float), tests)


if __name__ == "__main__":
    main()
