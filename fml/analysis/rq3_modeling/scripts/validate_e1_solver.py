"""Compare the E1 NumPy multinomial solver with an independent SciPy optimizer.

This validation uses deterministic synthetic data only and writes no model result
or scientific metric. scipy is optional and is used only by this check.
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import scipy


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import fit_multinomial_logistic


def main() -> None:
    seed = 20261110
    regularization = 0.03
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(41, 3))
    labels = np.tile(np.arange(3), 14)[:41]
    model = fit_multinomial_logistic(
        features, labels, n_classes=3, l2=regularization, max_iter=200, tolerance=1e-9
    )
    design = np.column_stack((np.ones(len(features)), features))
    class_count = 3

    def objective_and_gradient(flat: np.ndarray) -> tuple[float, np.ndarray]:
        weights = flat.reshape(design.shape[1], class_count - 1)
        logits = np.column_stack((design @ weights, np.zeros(len(features))))
        maximum = logits.max(axis=1, keepdims=True)
        shifted = logits - maximum
        log_normalizer = maximum[:, 0] + np.log(np.exp(shifted).sum(axis=1))
        probabilities = np.exp(logits - log_normalizer[:, None])
        loss = float(
            np.mean(log_normalizer - logits[np.arange(len(labels)), labels])
            + 0.5 * regularization * np.sum(weights[1:] ** 2)
        )
        gradient = design.T @ (probabilities[:, :-1] - np.eye(class_count)[labels, :-1]) / len(labels)
        gradient[1:] += regularization * weights[1:]
        return loss, gradient.ravel()

    oracle = minimize(
        objective_and_gradient,
        np.zeros((design.shape[1] * (class_count - 1),), dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000, "maxls": 100},
    )
    oracle_weights = oracle.x.reshape(design.shape[1], class_count - 1)
    oracle_logits = np.column_stack((design @ oracle_weights, np.zeros(len(features))))
    oracle_logits -= oracle_logits.max(axis=1, keepdims=True)
    oracle_probabilities = np.exp(oracle_logits)
    oracle_probabilities /= oracle_probabilities.sum(axis=1, keepdims=True)
    numpy_probabilities = model.predict_proba(features)
    max_probability_delta = float(np.max(np.abs(numpy_probabilities - oracle_probabilities)))
    objective_delta = abs(objective_and_gradient(model.weights[:, :-1].ravel())[0] - float(oracle.fun))
    passed = bool(
        model.converged
        and oracle.success
        and max_probability_delta <= 1e-6
        and objective_delta <= 1e-8
    )
    result = {
        "validation_type": "SYNTHETIC — NOT SCIENTIFIC RESULTS",
        "status": "PASSED" if passed else "FAILED",
        "seed": seed,
        "n_rows": len(features),
        "n_features": features.shape[1],
        "n_classes": class_count,
        "l2": regularization,
        "numpy_solver": {
            "name": "reference-class damped Newton",
            "converged": model.converged,
            "iterations": model.n_iter,
            "gradient_norm": model.final_gradient_norm,
        },
        "independent_solver": {
            "name": "SciPy L-BFGS-B",
            "version": scipy.__version__,
            "success": bool(oracle.success),
            "iterations": int(oracle.nit),
            "gradient_norm": float(np.linalg.norm(oracle.jac)),
        },
        "max_absolute_probability_difference": max_probability_delta,
        "absolute_objective_difference": objective_delta,
        "python": platform.python_version(),
    }
    output = ROOT / "reports/e1_solver_validation.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit("independent E1 solver comparison failed")


if __name__ == "__main__":
    main()
