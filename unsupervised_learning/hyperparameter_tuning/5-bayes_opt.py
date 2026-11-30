#!/usr/bin/env python3
"""Bayesian Optimization."""
import numpy as np
from scipy.stats import norm
GP = __import__('2-gp').GaussianProcess


class BayesianOptimization:
    """Performs Bayesian optimization on a noiseless 1D Gaussian process."""

    def __init__(self, f, X_init, Y_init, bounds, ac_samples, l=1,
                 sigma_f=1, xsi=0.01, minimize=True):
        """Class constructor."""
        self.f = f
        self.gp = GP(X_init, Y_init, l, sigma_f)
        self.X_s = np.linspace(bounds[0], bounds[1],
                               num=ac_samples).reshape(-1, 1)
        self.xsi = xsi
        self.minimize = minimize

    def acquisition(self):
        """Calculates the next best sample location (Expected Improvement).

        Returns:
            tuple: (X_next, EI) where X_next has shape (1,) and EI shape (s,).
        """
        mu, sigma = self.gp.predict(self.X_s)
        mu = mu.reshape(-1)
        sigma = sigma.reshape(-1)

        if self.minimize:
            sample_opt = np.min(self.gp.Y)
            imp = sample_opt - mu - self.xsi
        else:
            sample_opt = np.max(self.gp.Y)
            imp = mu - sample_opt - self.xsi

        with np.errstate(divide='ignore'):
            Z = np.where(sigma != 0, imp / sigma, 0)
            EI = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
            EI[sigma == 0.0] = 0.0

        X_next = self.X_s[np.argmax(EI)]
        return X_next, EI

    def optimize(self, iterations=100):
        """Optimizes the black-box function.

        Args:
            iterations (int): maximum number of iterations to perform.

        Returns:
            tuple: (X_opt, Y_opt), the optimal point and function value.
        """
        X_all = []
        for _ in range(iterations):
            X_next, _ = self.acquisition()
            if any(np.array_equal(X_next, x) for x in X_all):
                break
            Y_next = self.f(X_next)
            self.gp.update(X_next, Y_next)
            X_all.append(X_next)

        self.gp.X = self.gp.X[:-1]
        if self.minimize:
            index = np.argmin(self.gp.Y)
        else:
            index = np.argmax(self.gp.Y)

        X_opt = self.gp.X[index]
        Y_opt = self.gp.Y[index]
        return X_opt, Y_opt
