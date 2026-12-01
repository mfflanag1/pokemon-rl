"""Fit an observable comeback forecast on F64 and evaluate the fixed model on F66."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/reviews/f70-comeback-position-v1"
PANELS = ["f64-equal-2x-foul-play-v1", "f66-confirm-equal-2x-foul-play-v1"]
FEATURES = ["hpDamageBalance", "foeActiveHP", "foeLargestOffensiveBoost",
            "hazardBalance", "teraBalance", "bestImmediateDamageShare"]
PENALTY = 4.0


def read(file):
    return json.loads(file.read_bytes())


def dataset(rows, panel):
    games = read(ROOT / "artifacts/runs" / panel / "report.json")["games"]
    outcomes = {(g["episode"], g["candidate"]): g["score"] for g in games}
    subset = [r for r in rows if r["panel"] == panel]
    keys = [(r["episode"], r["side"]) for r in subset]
    assert len(keys) == len(set(keys))
    x = np.array([[r["features"][k] for k in FEATURES] for r in subset])
    y = np.array([outcomes[k] for k in keys], dtype=float)
    assert np.isfinite(x).all() and np.isin(y, [0, 1]).all()
    return x, y, np.array([k[0] for k in keys])


def logistic(z):
    return 1/(1+np.exp(-np.clip(z, -50, 50)))


def fit(x, y, w):
    center = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=w))
    scale[scale < 1e-8] = 1
    design = np.column_stack([np.ones(len(x)), (x-center)/scale])
    reg = np.diag([0.] + [PENALTY]*x.shape[1])
    b = np.zeros(design.shape[1])
    for _ in range(32):
        p = logistic(design @ b)
        score = design.T @ (w*(p-y)) + reg@b
        hessian = (design.T * (w*p*(1-p))) @ design + reg
        delta = np.linalg.solve(hessian, score)
        b -= delta
        if np.max(np.abs(delta)) < 1e-8:
            return center, scale, b
    raise RuntimeError("Fit did not converge")


def measures(y_train, y, p, train_weight, test_weight):
    baseline = np.average(y_train, weights=train_weight)
    mean = lambda v: np.average(v, weights=test_weight)
    forecast, actual = mean(p), mean(y)
    model_error, constant_error = mean((p-y)**2), mean((baseline-y)**2)
    return dict(training_rate=baseline, predicted_rate=forecast, observed_rate=actual,
                predicted_shift=forecast-baseline, observed_shift=actual-baseline,
                observed_minus_predicted=actual-forecast, brier=model_error,
                constant_brier=constant_error, brier_improvement=constant_error-model_error)


def main():
    rows = read(OUT / "features.json")
    x, y, index = dataset(rows, PANELS[0])
    test, truth, test_index = dataset(rows, PANELS[1])
    assert (len(y), len(truth)) == (123, 121)
    weights, test_weights = np.ones(len(y)), np.ones(len(truth))
    center, scale, b = fit(x, y, weights)
    predict = lambda x, c, s, b: logistic(b[0]+((x-c)/s)@b[1:])
    predictions = predict(test, center, scale, b)
    metrics = measures(y, truth, predictions, weights, test_weights)
    win, loss = predictions[truth==1], predictions[truth==0]
    auc = np.mean((win[:, None] > loss) + .5*(win[:, None] == loss))
    rng = np.random.default_rng(70001)
    draws = []
    for _ in range(4000):
        # Draw complete team pairs from both original schedules, including pairs
        # that contributed zero qualifying seats. Refit on resampled F64 only.
        w = np.bincount(rng.integers(128, size=128), minlength=128)[index]
        v = np.bincount(rng.integers(128, size=128), minlength=128)[test_index]
        p = predict(test, *fit(x, y, w))
        draws.append(measures(y, truth, p, w, v))
    ci = {k: np.quantile([d[k] for d in draws], [.025,.975]).tolist() for k in metrics}
    bands = []
    train_predictions = predict(x, center, scale, b)
    cuts = np.quantile(train_predictions, [1/3,2/3])
    for band in range(3):
        mask = np.searchsorted(cuts, predictions, side="right") == band
        bands.append(dict(games=int(mask.sum()), wins=int(truth[mask].sum()),
                          mean_prediction=float(predictions[mask].mean()) if mask.any() else None))
    result = dict(metrics=metrics, paired_95=ci, test_auc=auc, forecast_bands=bands,
                  training_cutpoints=cuts.tolist(), slope_penalty=PENALTY,
                  training_intercept=b[0], features={k:dict(training_mean=center[i], test_mean=test[:,i].mean(),
                  training_scale=scale[i], standardized_slope=b[i+1]) for i,k in enumerate(FEATURES)})
    with (OUT/"report.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
