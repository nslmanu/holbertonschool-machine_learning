#!/usr/bin/env python3
"""Tune a digit classifier with Gaussian-process Bayesian optimization.

Requirements:
    pip install GPy GPyOpt scikit-learn joblib

The script optimizes six MLPClassifier hyperparameters and writes a report to
bayes_opt.txt. Each time the validation score improves, it saves a checkpoint
whose filename contains the selected hyperparameter values.
"""

from pathlib import Path
import argparse

import GPyOpt
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


class DigitOptimizer:
    """Optimize an MLPClassifier on the scikit-learn digits dataset."""

    def __init__(self):
        """Load and split data, then configure a reproducible experiment."""
        digits = load_digits()
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            digits.data, digits.target, test_size=0.4, random_state=7,
            stratify=digits.target,
        )
        self.X_val, self.X_test, self.y_val, self.y_test = (
            train_test_split(
                X_holdout, y_holdout, test_size=0.5, random_state=7,
                stratify=y_holdout,
            )
        )
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.X_val = scaler.transform(self.X_val)
        self.X_test = scaler.transform(self.X_test)
        self.y_train = y_train
        self.best_score = -np.inf
        self.best_checkpoint = None
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(exist_ok=True)

    @staticmethod
    def decode(params):
        """Convert GPyOpt's numeric parameters into MLP arguments."""
        return {
            "hidden_units": int(round(params[0])),
            "learning_rate_init": 10 ** params[1],
            "alpha": 10 ** params[2],
            "batch_size": int(round(params[3])),
            "beta_1": float(params[4]),
            "validation_fraction": float(params[5]),
        }

    @staticmethod
    def checkpoint_name(params):
        """Build a readable, unique filename for a model checkpoint."""
        return (
            "mlp_h{hidden_units}_lr{learning_rate_init:.5f}_"
            "alpha{alpha:.7f}_batch{batch_size}_beta1{beta_1:.3f}_"
            "val{validation_fraction:.2f}.joblib"
        ).format(**params)

    def objective(self, candidates):
        """Return negative validation accuracies for GPyOpt to minimize."""
        losses = []
        for candidate in candidates:
            params = self.decode(candidate)
            model = MLPClassifier(
                hidden_layer_sizes=(params["hidden_units"],),
                learning_rate_init=params["learning_rate_init"],
                alpha=params["alpha"],
                batch_size=params["batch_size"],
                beta_1=params["beta_1"],
                early_stopping=True,
                validation_fraction=params["validation_fraction"],
                n_iter_no_change=8,
                max_iter=120,
                random_state=7,
            )
            model.fit(self.X_train, self.y_train)
            score = accuracy_score(self.y_val, model.predict(self.X_val))
            if score > self.best_score:
                self.best_score = score
                self.best_checkpoint = self.checkpoint_dir / self.checkpoint_name(
                    params
                )
                joblib.dump(
                    {"model": model, "parameters": params,
                     "validation_accuracy": score}, self.best_checkpoint
                )
            losses.append([-score])
        return np.array(losses)

    def optimize(self, iterations):
        """Run GPyOpt and return its optimizer after at most 30 evaluations."""
        evaluation_limit = min(iterations, 30)
        initial_samples = min(5, evaluation_limit)
        domain = [
            {"name": "hidden_units", "type": "discrete",
             "domain": (32, 48, 64, 80, 96, 128)},
            {"name": "learning_rate_log10", "type": "continuous",
             "domain": (-4.0, -1.5)},
            {"name": "alpha_log10", "type": "continuous",
             "domain": (-6.0, -2.0)},
            {"name": "batch_size", "type": "discrete",
             "domain": (16, 32, 64, 128)},
            {"name": "beta_1", "type": "continuous",
             "domain": (0.80, 0.99)},
            {"name": "validation_fraction", "type": "continuous",
             "domain": (0.10, 0.30)},
        ]
        optimizer = GPyOpt.methods.BayesianOptimization(
            f=self.objective, domain=domain, model_type="GP",
            acquisition_type="EI", acquisition_jitter=0.01,
            exact_feval=True, maximize=False, de_duplication=True,
            initial_design_numdata=initial_samples,
        )
        optimizer.run_optimization(
            max_iter=evaluation_limit - initial_samples
        )
        return optimizer

    def write_report(self, optimizer, requested_iterations):
        """Write the required optimization report to bayes_opt.txt."""
        best_params = self.decode(optimizer.x_opt)
        test_score = accuracy_score(self.y_test, self.load_best_model().predict(
            self.X_test
        ))
        lines = [
            "Bayesian optimization report", "=" * 28,
            "Model: sklearn.neural_network.MLPClassifier on digits data",
            "Metric optimized: validation accuracy (objective = -accuracy)",
            "Requested iterations: {}".format(requested_iterations),
            "Evaluations performed: {}".format(len(optimizer.Y)),
            "Best validation accuracy: {:.4f}".format(self.best_score),
            "Held-out test accuracy: {:.4f}".format(test_score),
            "Best checkpoint: {}".format(self.best_checkpoint),
            "Best hyperparameters:",
        ]
        lines.extend("  {}: {}".format(key, value)
                     for key, value in best_params.items())
        lines.append("Convergence (evaluation, best validation accuracy):")
        best_so_far = -np.inf
        for index, loss in enumerate(optimizer.Y.ravel(), start=1):
            best_so_far = max(best_so_far, -loss)
            lines.append("  {}, {:.4f}".format(index, best_so_far))
        Path("bayes_opt.txt").write_text("\n".join(lines) + "\n")

    def load_best_model(self):
        """Load the model stored in the best checkpoint."""
        return joblib.load(self.best_checkpoint)["model"]


def main():
    """Run the experiment from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.iterations <= 30:
        parser.error("--iterations must be between 1 and 30")
    experiment = DigitOptimizer()
    optimizer = experiment.optimize(args.iterations)
    experiment.write_report(optimizer, args.iterations)
    print("Best validation accuracy: {:.4f}".format(experiment.best_score))
    print("Checkpoint: {}".format(experiment.best_checkpoint))
    print("Report: bayes_opt.txt")


if __name__ == "__main__":
    main()
