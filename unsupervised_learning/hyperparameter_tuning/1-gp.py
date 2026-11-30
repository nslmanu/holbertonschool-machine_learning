#!/usr/bin/env python3
"""Gaussian Process."""
import numpy as np


class GaussianProcess:
    """Represents a noiseless 1D Gaussian process."""

    def __init__(self, X_init, Y_init, l=1, sigma_f=1):
        """Class constructor.

        Args:
            X_init (numpy.ndarray): shape (t, 1), the inputs sampled.
            Y_init (numpy.ndarray): shape (t, 1), the outputs of f(X_init).
            l (float): the length parameter for the kernel.
            sigma_f (float): standard deviation of the output of f.
        """
        self.X = X_init
        self.Y = Y_init
        self.l = l
        self.sigma_f = sigma_f
        self.K = self.kernel(X_init, X_init)

    def kernel(self, X1, X2):
        """Calculates the covariance kernel matrix (RBF) between two matrices.

        Args:
            X1 (numpy.ndarray): shape (m, 1).
            X2 (numpy.ndarray): shape (n, 1).

        Returns:
            numpy.ndarray of shape (m, n): the covariance kernel matrix.
        """
        sum_sq = np.sum(X1 ** 2, 1).reshape(-1, 1) + np.sum(X2 ** 2, 1)
        sqdist = sum_sq - 2 * np.dot(X1, X2.T)
        return self.sigma_f ** 2 * np.exp(-0.5 / self.l ** 2 * sqdist)

    def predict(self, X_s):
        """Predicts the mean and standard deviation of points in the GP.

        Args:
            X_s (numpy.ndarray): shape (s, 1), the points whose mean and
                standard deviation should be calculated.

        Returns:
            tuple: (mu, sigma) where mu has shape (s,) and sigma (s,).
        """
        K_s = self.kernel(self.X, X_s)
        K_ss = self.kernel(X_s, X_s)
        K_inv = np.linalg.inv(self.K)

        mu_s = K_s.T.dot(K_inv).dot(self.Y).reshape(-1)
        cov_s = K_ss - K_s.T.dot(K_inv).dot(K_s)
        sigma = np.diag(cov_s)
        return mu_s, sigma
