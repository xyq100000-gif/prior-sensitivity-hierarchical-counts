"""Two prior checks. Rate ordering in a historical window, and prediction with fewer peers."""

from hashlib import sha256
from itertools import combinations
import numpy as np

from .bayes import fit
from .comparison import compare
from .models import PRIORS, fold_indices
from .data import CUT, N, TEST, save, require


def ranking(t, out):
    """Descriptive, conditional on the public 2015-19 histories."""
    s, times = t.until(CUT).totals(5)
    means = []
    shifts = []
    for prior in PRIORS:
        post = fit(s, times, prior)
        m, v = post.rate(s, times)
        r = post.risk(s, times)
        w = post.shrinkage(times)
        for i, code in enumerate(t.codes):
            means.append(
                dict(
                    prior=prior,
                    area=code,
                    events=s[i],
                    billion_miles=times[i],
                    raw=s[i] / times[i],
                    mean=m[i],
                    sd=np.sqrt(v[i]),
                    above_population=r[i],
                    pool_weight=w[i],
                )
            )
        if prior != "wide":
            continue
        pairs = np.asarray(list(combinations(range(N), 2)), dtype=int)
        prob = compare(post, s, times, pairs)
        for (i, j), p in zip(pairs, prob):
            if (m[i] - m[j]) * (p - 0.5) < 0:
                if m[i] < m[j]:
                    i, j, p = j, i, 1 - p
                require(p < 0.5 and m[i] > m[j], "Unexpected reversal")
                shifts.append(
                    dict(
                        first=t.codes[i],
                        second=t.codes[j],
                        first_mean=m[i],
                        second_mean=m[j],
                        probability=p,
                        smaller_exposure=min(times[i], times[j]),
                    )
                )
    save(out / "rates.csv", means)
    save(out / "reversals.csv", sorted(shifts, key=lambda row: row["probability"]))


def peer_order(codes, folds, rep, block):
    """Real histories in a reproducible order, excluding an entire held-out fold."""
    eligible = np.flatnonzero(folds != block)

    def key(i):
        return sha256(f"prior/{rep}/{block}/{codes[i]}".encode()).digest()

    return np.asarray(sorted(eligible, key=key))


def thin_peers(t, out):
    folds = fold_indices(t.codes)
    rows = []
    for year in TEST:
        h = t.history(year)
        s, e = h.totals(5)
        for block in sorted(set(folds)):
            held = folds == block
            target = t.y[t.at(year), held]
            zero = np.zeros(held.sum(), int)
            future = h.e[-1, held]
            for rep in range(5):
                order = peer_order(t.codes, folds, rep, block)
                for cap in ((8, 32, len(order)) if rep == 0 else (8, 32)):
                    keep = order[:cap]
                    require(
                        not held[keep].any() and len(set(keep)) == cap, "Leaking peer sample"
                    )
                    for name in PRIORS:
                        p = fit(s[keep], e[keep], name)
                        lp = p.logpmf(zero, zero, future, target)
                        meta = p.summary()
                        rows.append(
                            dict(
                                year=year,
                                fold=block,
                                repeat=rep,
                                available="all" if cap > 32 else str(cap),
                                peers=cap,
                                held=len(target),
                                prior=name,
                                nll=-lp.mean(),
                                rate=meta["mean_rate"],
                                cv=meta["mean_cv"],
                            )
                        )
        print("Peer check", year, flush=True)
    save(out / "peers.csv", rows)
