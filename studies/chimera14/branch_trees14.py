"""Fit four conditional binary trees to produce a normalized endpoint forecast."""

from search14 import BRANCH_TREES, run

if __name__ == "__main__":
    run(tuple(BRANCH_TREES), "branch_trees", "sync_features.npz", tasks=["endpoint"])
