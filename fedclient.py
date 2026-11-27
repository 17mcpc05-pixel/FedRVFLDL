# client.py
import flwr as fl
import numpy as np
from sklearn.linear_model import Lasso

# Parameters
alpha = 0.1
dict_size = 50
n_features = 100

class FDLClient(fl.client.NumPyClient):
    def __init__(self, X_local, D_init):
        self.X_local = X_local  # shape: (n_features, n_samples)
        self.D = D_init.copy()

    def get_parameters(self):
        return [self.D]

    def set_parameters(self, parameters):
        self.D = parameters[0]

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        Y = self.X_local

        # Sparse coding using Lasso
        lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=1000)
        X_codes = np.zeros((dict_size, Y.shape[1]))
        for i in range(Y.shape[1]):
            lasso.fit(self.D, Y[:, i])
            X_codes[:, i] = lasso.coef_

        # Dictionary update (closed-form)
        D_new = (Y @ X_codes.T) @ np.linalg.pinv(X_codes @ X_codes.T + 1e-6 * np.eye(dict_size))
        D_new /= np.linalg.norm(D_new, axis=0) + 1e-8  # Normalize

        self.D = D_new
        return [self.D], len(Y.T), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        # Evaluation metric (optional): e.g., reconstruction error
        Y = self.X_local
        lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=1000)
        X_codes = np.zeros((dict_size, Y.shape[1]))
        for i in range(Y.shape[1]):
            lasso.fit(self.D, Y[:, i])
            X_codes[:, i] = lasso.coef_

        Y_hat = self.D @ X_codes
        loss = np.linalg.norm(Y - Y_hat, 'fro') / Y.size
        return loss, len(Y.T), {}

