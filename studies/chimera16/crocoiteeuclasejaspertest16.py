"""Check wound integration against a three-state matrix exponential and audit labels."""

from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasejasperstage16 import DATA, integrate, labels, np
from scipy.linalg import expm


def main():
    rng = np.random.default_rng(317)
    r = rng.uniform(0, 2, (100, 12))
    r[:10, 8:] = r[:10, :4] + r[:10, 4:8]
    r[10:20, 4:8] = 0
    r[20:30] = 0
    survival = np.exp(-np.cumsum(integrate(r), -1))
    for row, target in zip(r, survival, strict=True):
        p = np.array([1.0, 0.0, 0.0])
        for (a, b, c), t in zip(row.reshape(3, 4).T, target, strict=True):
            p = p @ expm([[-a - b, b, a], [0, -c, c], [0, 0, 0]])
            np.testing.assert_allclose(p[:2].sum(), t, atol=1e-12, rtol=1e-12)
    with np.load(DATA) as f:
        b = dict(f)
    idx = rotate(b["alive"])
    assert ((idx == np.arange(10)) & b["alive"]).sum() == (b["alive"].reshape(-1, 5).sum(1) == 1).sum()
    risk, y = labels(b, "staged")
    direct, wound, late = np.split(y, 3, -1)
    assert np.array_equal((direct + late).sum(-1), b["y"])
    assert np.all(wound.sum(-1) >= late.sum(-1))
    assert np.all(risk[y > 0] > 0)
    print(direct.sum(), wound.sum(), late.sum())


if __name__ == "__main__":
    main()
