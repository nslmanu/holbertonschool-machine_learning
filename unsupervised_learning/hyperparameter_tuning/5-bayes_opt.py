#!/usr/bin/env python3
"""Bayesian Optimization."""
import numpy as np
GP = __import__('2-gp').GaussianProcess


def _erf(x):
    """Approximates the error function (Abramowitz & Stegun 7.1.26)."""
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * \
        t * np.exp(-x * x)
    return sign * y


def _norm_cdf(x):
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + _erf(x / np.sqrt(2)))


def _norm_pdf(x):
    """Standard normal probability density function."""
    return np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)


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
            EI = imp * _norm_cdf(Z) + sigma * _norm_pdf(Z)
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

        if self.minimize:
            index = np.argmin(self.gp.Y)
        else:
            index = np.argmax(self.gp.Y)

        X_opt = self.gp.X[index]
        Y_opt = self.gp.Y[index]
        return X_opt, Y_opt
