import numpy as np 

class KNNClassifier:
  def __init__(self, k=5):
    self.k = k
    self.X = None
    self.y = None
  
  def fit(self, X, y):
    """
    X.shape = (N, D)
    y.shape = (N)
    """
    self.X = np.asarray(X, dtype=np.float32)
    self.y = np.asarray(y, dtype=np.int32)
    assert self.k < self.X.shape[0]

  def _l2_dist(self, A, B):
    """ 
    A: (n,d)
    B: (m,d) 
    return (n,m)
    """
    A2 = (A**2).sum(axis=1, keepdims=True)
    B2 = (B**2).sum(axis=1, keepdims=True).T

    AB = A @ B.T

    D2 = np.maximum(A2 + B2 - 2* AB, 0.0)
    return np.sqrt(D2)
  
  def predict(self, X):
    X = np.asarray(X, dtype=np.float32)
    D = self._l2_dist(X, self.X)

    idx = np.argpartition(D, kth=self.k-1, axis=-1)[:, :self.k]
    
    preds = []
    for row in idx:
      votes = {}
      for i in row:
        votes[self.y[i]] = votes.get(self.y[i], 0) + 1
      pred = sorted(votes.items(), key = lambda x: (-x[1], x[0]))[0][0]
      preds.append(pred)
    
    return np.asarray(preds, dtype=self.y.dtype)
  

class KNNRegressor:
  def __init__(self, k=5):
    self.k = k
    self.X = None
    self.y = None
  
  def fit(self, X, y):
    """
    X.shape = (N, D)
    y.shape = (N)
    """
    self.X = np.asarray(X, dtype=np.float32)
    self.y = np.asarray(y, dtype=np.float32)
  
  def _l2_dist(self, A, B):
    """ 
    A: (n,d)
    B: (m,d) 
    return (n,m)
    """
    A2 = (A**2).sum(axis=1, keepdims=True)
    B2 = (B**2).sum(axis=1, keepdims=True).T

    AB = A @ B.T

    D2 = np.maximum(A2 + B2 - 2* AB, 0.0)
    return np.sqrt(D2)
  
  def predict(self, X):
    X = np.asarray(X, dtype=np.float32)
    D = self._l2_dist(X, self.X)

    idx = np.argpartition(D, kth=self.k-1, axis=-1)[:, :self.k]
    
    preds = []
    for row in idx:
      pred = 0
      for i in row:
        pred += self.y[i]
      pred /= self.k
      preds.append(pred)
    
    return preds


class LinearRegressor:
  def __init__(self):
    self.W = None
    self.b = 0.0
  
  def fit(self, X, y):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    N, D = X.shape

    Xb = np.hstack([np.ones((N, 1)), X])  # Xb: (N, D+1)

    w_full = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y

    self.b = w_full[0, 0] # self.b: (1, 1)
    self.W = w_full[1:, 0]  # self.W: (D, 1)
  
  def predict(self, X):
    X = np.asarray(X, dtype=np.float32)
    return X @ self.W + self.b


class LinearRegressor_by_gradient:
  def __init__(self, lr=0.5, epoch=50):
    self.lr = lr
    self.epoch = epoch
    self.W = None
    self.b = 0.0
  
  def fit(self, X, y):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)

    N, D = X.shape

    W = np.zeros((D, 1), dtype=np.float32)
    b = 0.0

    for i in range(self.epoch):
      y_hat = X @ W + b
      err = y_hat - y

      loss = np.mean(err ** 2)
      grad_W = 2.0 / N * (X.T @ err)
      grad_b = 2.0 / N * err.sum()

      W -= self.lr * grad_W
      b -= self.lr * grad_b
      print(f"Epoch: {i}, loss: {loss}")
    
    self.W = W[:, 0]
    self.b = float(b)
  
  def predict(self, X):
    X = np.asarray(X, dtype=np.float32)
    return X @ self.W + self.b


class LogisticRegressor:
    def __init__(self, lr=1e-1, epoch=500):
        self.lr = lr
        self.epoch = epoch
        self.W = None
        self.b = 0.0

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        N, D = X.shape

        W = np.zeros((D, 1), dtype=np.float64)
        b = 0.0

        for _ in range(self.epoch):
            z = X @ W + b 
            p = self._sigmoid(z) 

            err = (p - y) 
            grad_W = (X.T @ err) / N 
            grad_b = err.mean() 

            W -= self.lr * grad_W
            b -= self.lr * grad_b

        self.W = W[:, 0] 
        self.b = float(b)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        z = X @ self.W + self.b
        return self._sigmoid(z) 

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(np.int64)













