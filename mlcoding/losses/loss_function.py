import numpy as np  


def mse_loss(y_pred, y_true):
  y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
  y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
  return np.mean((y_pred - y_true) ** 2)


def mae_loss(y_pred, y_true):
  y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
  y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
  return np.mean(np.abs(y_pred - y_true))


def bce_loss_from_probs(p, y_true, eps=1e-12):
  p = np.asarray(p, dtype=np.float64).reshape(-1)
  y = np.asarray(y_true, dtype=np.float64).reshape(-1)
  p = np.clip(p, eps, 1.0-eps)
  return -np.mean(y * np.log(p) + (1-y) * np.log(1-p))


def softmax(x, axis=1):
  x = np.asarray(x, dtype=np.float64)
  x = x - x.max(axis=axis, keepdims=True)
  e = np.exp(x)
  return e / np.sum(e, axis=axis, keepdims=True)


def cross_entropy_from_logits(logits, y_true):
  logits = np.asaary(logits, dtype=np.float64)
  y = np.asarray(y_true, dtype=np.int64).reshape(-1)
  z = logits - logits.max(axis=1, keepdims=True)
  log_probs = z - np.log(np.sum(np.exp(z), axis=1, keepdims=True))
  return -np.mean(log_probs[np.arange(len(y)), y])

