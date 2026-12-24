"""Victim attribution with side and event diagnostics."""

from crocoiteeuclasedimityscore16 import assess, dimity, read, store


def main():
    q = read("victim", dimity)
    q.update({k: v[:, 2] for k, v in read("sequence", store).items()})
    tests = [
        ("still", "now"),
        ("shape", "still"),
        ("shape", "now"),
        ("linedrift", "shape"),
        ("joint", "linedrift"),
        ("joint", "shape"),
        ("joint", "wrong"),
        ("joint", "reverse"),
        ("joint", "earlier"),
        ("change", "joint"),
    ]
    assess("control", q, read("field", store)["y"][:, 3].astype(float), tests)


if __name__ == "__main__":
    main()
