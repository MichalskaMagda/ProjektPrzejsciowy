"""Minimal CMA-ES (Hansen 2016, "The CMA Evolution Strategy: A Tutorial") on the unit box [0, 1]^d.

Black-box evolutionary optimization: rank-one + rank-mu covariance update and cumulative step-size
adaptation. Candidates outside the box are clipped before evaluation.
"""
import numpy as np


class CMAES:
    def __init__(self, x0, sigma0=0.3, popsize=None, seed=0):
        self.rng = np.random.default_rng(seed)
        self.mean = np.asarray(x0, dtype=float)
        self.dim = n = len(self.mean)
        self.sigma = sigma0
        self.popsize = popsize or 4 + int(3 * np.log(n))
        self.mu = self.popsize // 2
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = weights / weights.sum()
        self.mueff = 1.0 / (self.weights ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.C = np.eye(n)
        self.generation = 0

    def ask(self):
        values, vectors = np.linalg.eigh(self.C)
        self._B, self._D = vectors, np.sqrt(np.maximum(values, 1e-20))
        self._z = self.rng.standard_normal((self.popsize, self.dim))
        self._y = self._z * self._D @ self._B.T
        return np.clip(self.mean + self.sigma * self._y, 0.0, 1.0)

    def tell(self, losses):
        order = np.argsort(losses)[: self.mu]
        y = self._y[order]
        step = self.weights @ y
        self.mean = np.clip(self.mean + self.sigma * step, 0.0, 1.0)
        inv_sqrt = self._B @ np.diag(1 / self._D) @ self._B.T
        n = self.dim
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * inv_sqrt @ step
        self.generation += 1
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.generation)) < (1.4 + 2 / (n + 1)) * self.chi_n
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * step
        rank_mu = (self.weights[:, None] * y).T @ y
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc)
                  + (1 - hsig) * self.cc * (2 - self.cc) * self.C) + self.cmu * rank_mu)
        self.C = (self.C + self.C.T) / 2
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chi_n - 1))
        self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))
