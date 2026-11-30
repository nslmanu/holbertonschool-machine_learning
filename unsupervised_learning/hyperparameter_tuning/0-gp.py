#!/usr/bin/env python3
"""Gaussian process initialization."""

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
