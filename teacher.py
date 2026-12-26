from channels import link, np
from settings import TRAIN, VALID, TEST


def rate(z, j):
    p = abs(z) ** 2
    s = p.diagonal(axis1=-2, axis2=-1)
    return (0.8 * np.log2(1 + s / (1 + j + p.sum(-1) - s))).sum(-1)


def search(k, cache):
    assert k in TRAIN and k not in VALID + TEST
    with np.load(cache / f"{k}.npz") as f:
        H = f["H"][:, :, :36].astype(complex)
        J = f["J"][:, :, :36].astype(float)
        X = f["X"]
    n, devices = H.shape[:2]
    t = np.arange(n)

    def get(a):
        return rate(
            H[t[:, None], np.arange(devices), a].sum(1), J[t[:, None], np.arange(devices), a].sum(1)
        )

    def candidates(a, i):
        h = sum(H[t, j, a[:, j]] for j in range(devices) if i != j)
        noise = sum(J[t, j, a[:, j]] for j in range(devices) if i != j)
        return rate(h[:, None] + H[:, i], noise[:, None] + J[:, i])

    base = np.full((n, devices), 21)
    best = get(base)
    fixed = best.copy()
    acts = base.copy()
    for a in [
        base.copy(),
        np.repeat(rate(H.sum(1), J.sum(1)).argmax(1)[:, None], devices, 1),
    ]:
        for _ in range(5):
            prev = a.copy()
            for i in range(devices):
                r = candidates(a, i)
                r[t, a[:, i]] += 1e-10
                a[:, i] = r.argmax(1)
            if np.array_equal(prev, a):
                break
        y = get(a)
        sel = y > best + 1e-10
        acts[sel] = a[sel]
        best[sel] = y[sel]
    # Per-axis counterfactual costs, varying only one direction at a time
    costs = []
    for i in range(devices):
        r = candidates(acts, i).reshape(n, 6, 6)
        costs.extend([r[t, :, acts[:, i] % 6], r[t, acts[:, i] // 6, :]])
    costs = np.stack(costs, 1)
    costs = costs.max(-1, keepdims=True) - costs
    S = []
    rho = np.zeros(H.shape[-1])
    for j, a in enumerate(acts):
        S.append(np.r_[X[j], X[max(j - 1, 0)], rho])
        rates, rho = link(H[j], J[j], a)
        assert abs(rates.sum() - best[j]) < 1e-6
    return S, np.stack([acts // 6, acts % 6], -1).reshape(n, 2 * devices), costs, best, fixed
