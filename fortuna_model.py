from dataclasses import dataclass
import json
import numpy as np

tiny_number = 1e-9

# Helper function
def phi(step_m, k1, k2):

   # denom is the denominator (nevner)
   denom = (k2 - k1)

   # Ensures that the denominator is not 0
   if abs(denom) < tiny_number:
        denom = tiny_number if denom >= 0 else -tiny_number

   return step_m * (k2 / denom)


@dataclass
class FortunaModel:

    theta0: float = 0.0
    theta1: float = 1.0

    # Prediction for many rows of data
    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        #F For each row in X, calculate phi with our phi function
        phis = np.array([phi(s, k1, k2) for (k1, k2, s) in X])  #calculates phi for each row
        return self.theta0 + self.theta1 * phis


    # Saves model parameters (theta0, theta1) to json file
    def save(self, path:str) -> None:
        with open(path, "w") as f:
            json.dump({"theta0": self.theta0, "theta1": self.theta1}, f)


    # with staticmethond, the method is called directly on the class and not in an object.
    # Reads the model parameters from a json file, and creates a new fortuna model
    @staticmethod
    def load(path:str) -> "FortunaModel":
        with open(path, "r") as f:
            d = json.load(f)
        return FortunaModel(theta0=d["theta0"], theta1=d["theta1"])


# Loss function - Mean Squared error
# Converts predictions and the real values to an array
def mse(yhat: np.ndarray, y: np.ndarray) -> float:
    yhat = np.asarray(yhat, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean((y-yhat) ** 2))


# Tries many different theta0 and theta1
# Chooses the combination wih lowest MSE
def fortuna_train(X, y, num_trials: int = 20000, seed: int = 42):

    rng = np.random.RandomState(seed)
    X = np.asarray(X, dtype=float) # Data to array
    y = np.asarray(y, dtype=float) # real value to array

    phis = np.array([phi(s, k1, k2) for (k1, k2, s) in X])

    # baseline-model
    best_theta0, best_theta1 = 0, 1.0
    best_loss = mse(best_theta0 + best_theta1 * phis, y)

    # Tries many different models from normal distribution
    for _ in range(num_trials):

        theta0 = rng.normal(loc=0.0, scale=5.0)
        theta1 = rng.normal(loc=1.0, scale=0.1)

        yhat = theta0 + theta1 * phis
        L = mse(yhat, y)

        # If a better model, return the model with the best parameter + loss
        if L < best_loss:
            best_theta0, best_theta1, best_loss = theta0, theta1, L

    return FortunaModel(theta0=best_theta0, theta1 =best_theta1), best_loss