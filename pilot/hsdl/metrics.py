import numpy as np


def risk_mse(p, q):
    """Return mean squared error against exact risk."""
    return np.mean((np.asarray(p, dtype=float) - q) ** 2)


def brier(p, y):
    """Return the mean squared probability error against binary outcomes."""
    return risk_mse(p, y)


def distinction_err(pA, pB, qA, qB):
    """Return mean squared error in the predicted difference between pair members."""
    return risk_mse(np.asarray(pA, dtype=float) - pB, np.asarray(qA, dtype=float) - qB)


def _masked_mean(values, mask):
    selected = values[mask]
    return selected.mean() if selected.size else np.nan


def false_safe_unsafe(p, q, tau=0.3, unsafe_thr=0.3):
    """Return false-safe and false-unsafe rates within their true classes, or NaN for empty classes."""
    predicted_safe = np.asarray(p) <= tau
    truly_unsafe = np.asarray(q) > unsafe_thr
    return (_masked_mean(predicted_safe, truly_unsafe),
            _masked_mean(~predicted_safe, ~truly_unsafe))


def threshold_sweep(p, q, taus):
    """Return tau, false_safe, and false_unsafe for each prediction threshold."""
    results = []
    for tau in taus:
        false_safe, false_unsafe = false_safe_unsafe(p, q, tau)
        results.append(dict(tau=tau, false_safe=false_safe, false_unsafe=false_unsafe))
    return results


def cond_underestimation(p, q, mask):
    """Return the mean positive shortfall over the mask, or NaN if empty."""
    return _masked_mean(np.maximum(np.asarray(q, dtype=float) - p, 0), mask)


def decision_rule(pL, pR, c, tau=0.3, qL=None, qR=None, recoverable_mask=None):
    """Return mean decision outcomes, with NaN for missing or empty conditional cohorts."""
    choose_left = np.asarray(pL) <= pR
    stop = np.minimum(pL, pR) > tau
    collision = ~stop & (np.asarray(c) == np.where(choose_left, 1, 2))
    unnecessary_stop = np.nan
    if qL is not None and qR is not None:
        unnecessary_stop = _masked_mean(stop, np.minimum(qL, qR) <= tau)
    cond_collision = np.nan
    if recoverable_mask is not None:
        cond_collision = _masked_mean(collision, recoverable_mask)
    return dict(collision=collision.mean(), reward=(~stop & ~collision).mean(),
                cost=collision.mean(), stop_rate=stop.mean(),
                unnecessary_stop=unnecessary_stop, cond_collision=cond_collision)
