#!/usr/bin/env python3
"""Bayesian optimization with Expected Improvement."""

import numpy as np
from scipy.stats import norm

GP = __import__('2-gp').GaussianProcess


class BayesianOptimization:
    """Performs Bayesian optimization on a noiseless 1D process."""

    def __init__(self, f, X_init, Y_init, bounds, ac_samples,
                 l=1, sigma_f=1, xsi=0.01, minimize=True):
        """Initialize the optimizer and its Gaussian-process surrogate."""
        self.f = f
        self.gp = GP(X_init, Y_init, l, sigma_f)
        self.X_s = np.linspace(bounds[0], bounds[1], ac_samples).reshape(
            ac_samples, 1
        )
        self.xsi = xsi
        self.minimize = minimize

    def acquisition(self):
        """Calculate the next sample location using Expected Improvement."""
        mu, sigma = self.gp.predict(self.X_s)
        mu = mu.reshape(-1)

        if self.minimize:
            improvement = np.min(self.gp.Y) - mu - self.xsi
        else:
            improvement = mu - np.max(self.gp.Y) - self.xsi

        with np.errstate(divide='ignore', invalid='ignore'):
            Z = improvement / sigma
            EI = improvement * norm.cdf(Z) + sigma * norm.pdf(Z)
            EI[sigma == 0] = 0

        X_next = self.X_s[np.argmax(EI)]
        return X_next, EI

    def optimize(self, iterations=100):
        """Optimize the black-box function for up to ``iterations`` steps."""
        for _ in range(iterations):
            X_next, _ = self.acquisition()

            if np.any(np.isclose(X_next, self.gp.X)):
                break

            Y_next = self.f(X_next)
            self.gp.update(X_next, Y_next)

        if self.minimize:
            optimum_index = np.argmin(self.gp.Y)
        else:
            optimum_index = np.argmax(self.gp.Y)

        X_opt = self.gp.X[optimum_index]
        Y_opt = self.gp.Y[optimum_index]
        return X_opt, Y_opt
