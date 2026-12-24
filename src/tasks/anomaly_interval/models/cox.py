"""Cause-specific Cox comparator with Breslow ties on ten discrete event times."""
import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler


def breslow(x, time, event, horizon=10):
    """Estimate one cause with the other cause censored at its observed time."""
    if not event.any():
        raise ValueError("No events for this cause")
    failures = np.bincount(time[event], minlength=horizon+1)[1:].astype(float)
    cases = x[event].sum(axis=0)

    def increments(beta):
        eta = x @ beta
        weight = np.exp(eta)
        by_day = np.bincount(time, weights=weight, minlength=horizon+1)[1:]
        totals = by_day[::-1].cumsum()[::-1]
        return weight, totals, failures / np.maximum(totals, 1e-100)

    def objective(beta):
        weight, totals, hazard = increments(beta)
        loss = failures @ np.log(np.maximum(totals, 1e-100)) - cases @ beta
        grad = x.T @ (weight * hazard.cumsum()[time-1]) - cases
        return loss / event.sum(), grad / event.sum()

    solution = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                        options={"maxiter": 300, "ftol": 1e-11})
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x, increments(solution.x)[2]


def predict_cox(train, x_train, x_val, x_test):
    """Convert cause-specific cumulative hazard jumps to daily first-event probabilities."""
    scaler = StandardScaler().fit(x_train)
    x = scaler.transform(x_train).astype(float)
    time = np.where(train.delta == 1, train.T_on, 10).astype(int)
    fits = [breslow(x, time, train.R.to_numpy() == sign) for sign in (-1, 1)]

    def predict(features):
        z = scaler.transform(features).astype(float)
        hazards = np.stack([np.exp(z @ coef)[:, None]*base for coef, base in fits], axis=-1)
        total = hazards.sum(axis=2)
        before = np.exp(-(total.cumsum(axis=1)-total))
        mass = before * -np.expm1(-total)
        joint = (mass[:, :, None] * hazards / np.maximum(total[:, :, None], 1e-30)).reshape(len(z), 20)
        p = joint.sum(axis=1)
        return p, joint / np.maximum(p[:, None], 1e-30)

    return predict(x_val), predict(x_test)
