"""A forecast of the sum followed by a coherent allocation of integer counts."""

import numpy as np
from scipy.special import gammaln, logsumexp

from . import direct_sum, joint
from .data import K, TEST, require, save
from .distribution import Prediction
from .stability import direct


def weights(p, c):
    p = np.asarray(p, float)
    require(
        p.ndim == 1 and len(p) > 1 and np.all((0 < p) & (p < 1)) and abs(p.sum() - 1) < 1e-10,
        "Invalid composition",
    )
    require(c is None or np.isfinite(c) and c > 0, "Invalid concentration")
    return p


def concentration(a, p):
    """Match the trace of a first-order approximation to the covariance of shares."""
    p = weights(p, None)
    a = np.asarray(a, float)
    require(a.shape == p.shape and np.all(np.isfinite(a) & (a > 0)), "Invalid shape")

    # Keep tiny complementary shares when a single area dominates the panel.
    def others(v):
        return np.r_[0.0, np.cumsum(v[:-1])] + np.r_[np.cumsum(v[:0:-1])[::-1], 0.0]

    rest = others(p)
    trace = (p * p / a) @ (rest**2 + others(p * p))
    c = (p @ rest) / trace - 1
    require(np.isfinite(c) and c > 0, "Share variance is incompatible with a finite Dirichlet")
    return c


def vector_log(y, p, c=None):
    """Log mass of the full composition conditional on its observed total."""
    p = weights(p, c)
    y = np.asarray(y)
    require(y.shape == p.shape and y.dtype.kind in "iu" and np.min(y) >= 0, "Invalid counts")
    s = int(y.sum())
    coefficient = gammaln(s + 1) - gammaln(y.astype(float) + 1).sum()
    if c is None:
        return coefficient + y @ np.log(p)
    a = c * p
    # Cancel the large log-gamma terms analytically as c approaches infinity.
    extra = sum(np.log1p(np.arange(int(v), dtype=float) / k).sum() for v, k in zip(y, a))
    return coefficient + y @ np.log(p) + extra - np.log1p(np.arange(s, dtype=float) / c).sum()


def integrate(s, matrix, p, c):
    """Marginalise S at each area using adjacent binomial or beta-binomial masses."""
    # Process a block of areas and one or more alternative laws of the total.
    u = p[:, None]
    if c is None:
        log_zero = np.log1p(-u) * s
        odds = u / (1 - u)
    else:
        a, b = c * u, c * (1 - u)
        # Each additional draw is outside this area given no earlier draw was here.
        j = np.arange(int(s[-1]), dtype=float)
        z = np.log1p(-u * (c / (c + j)))
        near = p > 0.5
        if near.any():
            z[near] = np.log((b[near] + j) / (c + j))
        log_zero = np.column_stack([np.zeros(len(p)), np.cumsum(z, axis=1)])[:, s.astype(int)]
    # If a near-deterministic component underflows at zero, start it in logs.
    logs = log_zero.min() < -630
    current = log_zero if logs else np.exp(log_zero)
    out = np.zeros((len(p), matrix.shape[1], K + 1))
    for k in range(min(K, int(s[-1])) + 1):
        out[:, :, k] = (np.exp(current) if logs else current) @ matrix
        if k == K:
            break
        positive = s > k
        count = np.where(positive, s - k, 1.0)
        factor = count / (k + 1)
        if c is None:
            ratio = factor * odds
        else:
            ratio = factor * (a + k) / (b + (count - 1))
        if logs:
            current += np.log(ratio)
            current[:, ~positive] = -np.inf
        else:
            current *= ratio
            current[:, ~positive] = 0
    return out


def alternatives(qs, p, c):
    p = weights(p, c)
    q = np.array(qs, float)
    require(
        q.ndim == 2
        and q.shape[1] > 1
        and np.min(q) >= 0
        and np.min(q[:, 1:].sum(axis=1)) > 0
        and np.max(abs(q.sum(axis=1) - 1)) < 1e-10,
        "Invalid total distribution",
    )
    s = np.flatnonzero(q.max(axis=0) > 0).astype(float)
    mat = np.ascontiguousarray(q[:, s.astype(int)].T)
    means = s @ mat
    var = ((s[:, None] - means) ** 2 * mat).sum(axis=0)
    # Law of total variance, including dispersion from the uncertain shares.
    multiplier = means if c is None else means + ((s * (s - 1)) @ mat) / (c + 1)
    second = p[:, None] ** 2 * var + (p * (1 - p))[:, None] * multiplier
    pmf = np.concatenate([integrate(s, mat, p[j : j + 16], c) for j in range(0, len(p), 16)])
    return [Prediction(p * m, second[:, i], pmf[:, i, :]) for i, m in enumerate(means)]


def allocate(q, p, c=None):
    """Return each area's marginal forecast. Require some positive mass above S=0."""
    return alternatives([q], p, c)[0]


def mixture_log(y, a, mu, cv, shared):
    """Joint log probability under the two bottom-up dependence choices."""
    terms = joint.multipliers(cv)
    weights = np.log([w for _, w in terms])
    conditional = []
    for u, _ in terms:
        x = mu * u
        conditional.append(
            gammaln(a + y)
            - gammaln(a)
            - gammaln(y + 1)
            - a * np.log1p(x / a)
            - y * np.log1p(a / x)
        )
    logp = np.stack(conditional)
    if shared:
        return logsumexp(logp.sum(axis=1) + weights)
    return logsumexp(logp + weights[:, None], axis=0).sum()


def plans(h):
    a, mu = joint.roads(h, h.e[-1])
    p = mu / mu.sum()
    c = concentration(a, p)
    levels = [direct(h, trend) for trend in [False, True]]
    rows = []
    for label, scale in (("multi", None), ("dirichlet", c)):
        for name, q, local in zip(("level", "drift"), levels, alternatives(levels, p, scale)):
            rows.append((name + "_" + label, q, local, scale))
    return a, mu, p, rows


def evaluate(t, out):
    rows = []
    ledger = []
    for year in TEST:
        h = t.history(year)
        a, mu, p, top = plans(h)
        y = t.y[t.at(year)]
        s = int(y.sum())

        def log(name, q, local, vec, tot, scale=""):
            require(abs(tot - np.log(q[s])) < 1e-9, "Inconsistent total score")
            require(abs(np.arange(len(q)) @ q - local.mean.sum()) < 1e-6, "Incoherent means")
            loss = local.metrics(y, h.threshold())
            obs = joint.score(q, s)
            alloc = vec - tot
            require(alloc <= 0 and tot <= 0, "Composition probability")
            rows.append(
                dict(
                    year=year,
                    method=name,
                    concentration=scale,
                    mean=local.mean.sum(),
                    nll=loss["nll"].mean(),
                    mae=loss["mae"].mean(),
                    rps=loss["rps"].mean(),
                    covered=loss["coverage"].mean(),
                    area_width=loss["width"].mean(),
                    total_rps=obs["rps"],
                    total_hit=obs["covered"],
                    total_width=obs["width"],
                    joint_loss=-vec,
                    total_loss=-tot,
                    allocation_loss=-alloc,
                )
            )
            for i, code in enumerate(t.codes):
                ledger.append(
                    dict(
                        year=year,
                        method=name,
                        area=code,
                        nll=loss["nll"][i],
                        mean=local.mean[i],
                        variance=local.var[i],
                        observed=y[i],
                    )
                )

        for cv in (0.04, 0.08):
            local = joint.marginal(a, mu, cv)
            # Use absolute masses from direct convolution for the aggregate
            # log score. Tiny tail probabilities are sensitive to FFT roundoff.
            sums = direct_sum.distribution(a, mu, cv, joint.WIDTH - 1)
            for is_shared, dist in enumerate(sums):
                likelihood = mixture_log(y, a, mu, cv, is_shared)
                tag = ("shared" if is_shared else "independent") + str(round(cv * 100))
                log(tag, dist, local, likelihood, np.log(dist[s]))
        for tag, q, local, scale in top:
            likelihood = np.log(q[s])
            log(
                tag,
                q,
                local,
                likelihood + vector_log(y, p, scale),
                likelihood,
                scale if scale is not None else "",
            )
        print("Reconcile", year, flush=True)
    save(out / "coherence.csv", rows)
    save(out / "coherence_areas.csv", ledger)
