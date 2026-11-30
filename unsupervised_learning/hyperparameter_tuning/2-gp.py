#!/usr/bin/env python3
"""Gaussian process updates."""

import numpy as np


class GaussianProcess:
    """Represents a noiseless 1D Gaussian process."""

    def __init__(self, X_init, Y_init, l=1, sigma_f=1):
        """Initialize the process with the observations already available."""
        self.X = X_init
        self.Y = Y_init
        self.l = l
        self.sigma_f = sigma_f
        self.K = self.kernel(X_init, X_init)

    def kernel(self, X1, X2):
        """Calculate the RBF covariance matrix between X1 and X2."""
        squared_distance = (X1 - X2.T) ** 2
        return self.sigma_f ** 2 * np.exp(
            -squared_distance / (2 * self.l ** 2)
        )

    def predict(self, X_s):
        """Predict the mean and variance of the points in X_s."""
        K_s = self.kernel(self.X, X_s)
        K_ss = self.kernel(X_s, X_s)
        K_inv = np.linalg.inv(self.K)

        mu = K_s.T @ K_inv @ self.Y
        covariance = K_ss - K_s.T @ K_inv @ K_s
        sigma = np.diag(covariance)

        return mu, sigma

    def update(self, X_new, Y_new):
        """Add one observed point and refresh the covariance matrix."""
        self.X = np.vstack((self.X, X_new))
        self.Y = np.vstack((self.Y, Y_new))
        self.K = self.kernel(self.X, self.X)
