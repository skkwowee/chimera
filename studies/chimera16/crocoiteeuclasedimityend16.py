"""Victim attribution with side and event diagnostics."""

from crocoiteeuclasedimityscore16 import assess, dimity, read, store


def main():
    q = read("victim", dimity)
    q.update({k: v[:, 2] for k, v in read("sequence", store).items()})
    q.update(read("hold", dimity))
    tests = [
        ("source", "shape"),
        ("target", "shape"),
        ("source", "target"),
        ("joint", "source"),
        ("joint", "target"),
        ("apart", "joint"),
        ("held", "joint"),
        ("held", "fixed"),
        ("held", "back"),
        ("cross", "joint"),
        ("cross", "held"),
    ]
    assess("end", q, read("field", store)["y"][:, 3].astype(float), tests)


if __name__ == "__main__":
    main()
