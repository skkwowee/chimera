"""Victim attribution with side and event diagnostics."""

from crocoiteeuclasedimityscore16 import assess, dimity, read, store


def main():
    q = read("victim", dimity)
    q.update({k: v[:, 2] for k, v in read("sequence", store).items()})
    q.update(read("match", dimity))
    tests = [
        ("joint", "mean"),
        ("joint", "union"),
        ("joint", "paired"),
        ("residual", "union"),
        ("full", "paired"),
        ("full", "joint"),
    ]
    assess("pair", q, read("field", store)["y"][:, 3].astype(float), tests)


if __name__ == "__main__":
    main()
