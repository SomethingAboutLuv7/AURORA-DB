import numpy as np
import pickle
import os

class NumpyAutoencoder:
    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=2, learning_rate=0.01):
        self.lr = learning_rate
        # Xavier-like weights initialization
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, latent_dim) * 0.1
        self.b2 = np.zeros((1, latent_dim))
        self.W3 = np.random.randn(latent_dim, hidden_dim) * 0.1
        self.b3 = np.zeros((1, hidden_dim))
        self.W4 = np.random.randn(hidden_dim, input_dim) * 0.1
        self.b4 = np.zeros((1, input_dim))

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_deriv(self, x):
        return (x > 0).astype(float)

    def forward(self, X):
        self.h1 = self._relu(np.dot(X, self.W1) + self.b1)
        self.h2 = self._relu(np.dot(self.h1, self.W2) + self.b2)
        self.h3 = self._relu(np.dot(self.h2, self.W3) + self.b3)
        self.out = np.dot(self.h3, self.W4) + self.b4  # Linear activation output
        return self.out

    def fit(self, X, epochs=100, batch_size=32):
        X = np.array(X)
        losses = []
        for epoch in range(epochs):
            indices = np.arange(X.shape[0])
            np.random.shuffle(indices)
            epoch_loss = 0
            
            for start in range(0, X.shape[0], batch_size):
                end = start + batch_size
                batch_X = X[indices[start:end]]
                
                # Forward Pass
                out = self.forward(batch_X)
                loss = np.mean((out - batch_X) ** 2)
                epoch_loss += loss
                
                # Backward Pass (Vanilla SGD gradients calculations)
                dout = 2 * (out - batch_X) / batch_X.shape[0]
                dW4 = np.dot(self.h3.T, dout)
                db4 = np.sum(dout, axis=0, keepdims=True)
                
                dh3 = np.dot(dout, self.W4.T) * self._relu_deriv(self.h3)
                dW3 = np.dot(self.h2.T, dh3)
                db3 = np.sum(dh3, axis=0, keepdims=True)
                
                dh2 = np.dot(dh3, self.W3.T) * self._relu_deriv(self.h2)
                dW2 = np.dot(self.h1.T, dh2)
                db2 = np.sum(dh2, axis=0, keepdims=True)
                
                dh1 = np.dot(dh2, self.W2.T) * self._relu_deriv(self.h1)
                dW1 = np.dot(batch_X.T, dh1)
                db1 = np.sum(dh1, axis=0, keepdims=True)
                
                # Updating Weights
                self.W1 -= self.lr * dW1; self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2; self.b2 -= self.lr * db2
                self.W3 -= self.lr * dW3; self.b3 -= self.lr * db3
                self.W4 -= self.lr * dW4; self.b4 -= self.lr * db4
                
            losses.append(epoch_loss)
        return losses

    def reconstruction_error(self, X):
        X = np.array(X)
        out = self.forward(X)
        return np.mean((out - X) ** 2, axis=1 if X.ndim > 1 else 0)

    def feature_errors(self, X):
        X = np.array(X)
        out = self.forward(X)
        return (out - X) ** 2


class AnomalyDetector:
    def __init__(self, config):
        self.config = config
        self.model_path = config['anomaly_detection']['model_path']
        self.k = config['anomaly_detection']['threshold_multiplier']
        self.ae = NumpyAutoencoder()
        self.threshold = 1.0
        
    def train(self, X_normal, epochs=100):
        self.ae.fit(X_normal, epochs=epochs)
        errors = self.ae.reconstruction_error(X_normal)
        self.threshold = np.mean(errors) + self.k * np.std(errors)

    def detect(self, sample):
        X = np.array(sample).reshape(1, -1)
        score = float(self.ae.reconstruction_error(X)[0])
        feat_err = self.ae.feature_errors(X)[0].tolist()
        is_anomaly = score > self.threshold
        
        return {
            "anomaly_score": score,
            "is_anomaly": is_anomaly,
            "feature_errors": feat_err,
            "threshold": self.threshold,
            "status": "ANOMALY" if is_anomaly else "NORMAL"
        }

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump((self.ae, self.threshold), f)

    def load(self):
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.ae, self.threshold = pickle.load(f)