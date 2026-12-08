"""Model implementations used by RQ3. Optional dependencies load on demand."""

from __future__ import annotations

import numpy as np

from .schema import N_CLASSES


class FrequencyPrior:
    """Empirical 13-zone frequency prior learned from the training split."""

    def __init__(self, *, alpha: float = 0.0):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self.class_prior_: np.ndarray | None = None

    def fit(self, x, y=None) -> "FrequencyPrior":
        labels = np.asarray(x if y is None else y, dtype=np.int64)
        if labels.ndim != 1 or not len(labels):
            raise ValueError("frequency prior needs a non-empty one-dimensional training label array")
        if np.any((labels < 0) | (labels >= N_CLASSES)):
            raise ValueError("target indices must lie in 0..12")
        counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float64)
        self.class_prior_ = (counts + self.alpha) / (len(labels) + self.alpha * N_CLASSES)
        return self

    def predict_proba(self, x) -> np.ndarray:
        if self.class_prior_ is None:
            raise RuntimeError("frequency prior is not fit")
        return np.tile(self.class_prior_, (len(x), 1))

    def predict(self, x) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)


class MultinomialLogisticRegression:
    """L2-regularized multinomial logistic regression implemented with NumPy/Adam."""

    def __init__(self, *, l2: float = 1.0, learning_rate: float = 0.03, max_epochs: int = 400, seed: int = 2026):
        if l2 < 0 or learning_rate <= 0 or max_epochs < 1:
            raise ValueError("invalid multinomial logistic regression hyperparameters")
        self.l2 = float(l2)
        self.learning_rate = float(learning_rate)
        self.max_epochs = int(max_epochs)
        self.seed = int(seed)
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def fit(self, x, y) -> "MultinomialLogisticRegression":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 2 or y.shape != (len(x),) or not len(y):
            raise ValueError("X must be a non-empty matrix with one target per row")
        if not np.isfinite(x).all() or np.any((y < 0) | (y >= N_CLASSES)):
            raise ValueError("X must be finite and target indices must lie in 0..12")
        n, features = x.shape
        weights = np.zeros((features, N_CLASSES), dtype=np.float64)
        bias = np.zeros(N_CLASSES, dtype=np.float64)
        target = np.zeros((n, N_CLASSES), dtype=np.float64)
        target[np.arange(n), y] = 1.0
        m_w = np.zeros_like(weights)
        v_w = np.zeros_like(weights)
        m_b = np.zeros_like(bias)
        v_b = np.zeros_like(bias)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.loss_history_ = []

        for epoch in range(1, self.max_epochs + 1):
            logits = x @ weights + bias
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = (probabilities - target) / n
            grad_w = x.T @ grad_logits + self.l2 * weights
            grad_b = grad_logits.sum(axis=0)
            m_w = beta1 * m_w + (1.0 - beta1) * grad_w
            v_w = beta2 * v_w + (1.0 - beta2) * np.square(grad_w)
            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * np.square(grad_b)
            weights -= self.learning_rate * (m_w / (1.0 - beta1**epoch)) / (np.sqrt(v_w / (1.0 - beta2**epoch)) + eps)
            bias -= self.learning_rate * (m_b / (1.0 - beta1**epoch)) / (np.sqrt(v_b / (1.0 - beta2**epoch)) + eps)
            chosen = np.clip(probabilities[np.arange(n), y], eps, 1.0)
            loss = float(-np.mean(np.log(chosen)) + 0.5 * self.l2 * np.square(weights).sum())
            self.loss_history_.append(loss)

        self.coef_, self.intercept_ = weights, bias
        return self

    def predict_proba(self, x) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("multinomial logistic regression is not fit")
        x = np.asarray(x, dtype=np.float64)
        logits = x @ self.coef_ + self.intercept_
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def predict(self, x) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)


def make_lightgbm_classifier(*, seed: int = 2026, params: dict | None = None):
    """Create a 13-class LightGBM model or report its missing optional package."""
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise RuntimeError("LightGBM is optional; install modeling/rq3/requirements-lightgbm.txt to train the S/U/T tree models") from exc
    options = {
        "objective": "multiclass",
        "num_class": N_CLASSES,
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }
    options.update(params or {})
    return LGBMClassifier(**options)


class SmallGRUClassifier:
    """Small single-layer GRU using validation log loss for optional early stopping."""

    def __init__(self, *, input_size: int, hidden_size: int = 32, epochs: int = 100, learning_rate: float = 0.001, batch_size: int = 32, patience: int = 12, seed: int = 2026):
        if input_size < 1 or hidden_size < 1 or epochs < 1 or batch_size < 1 or patience < 1:
            raise ValueError("invalid GRU dimensions or training settings")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.epochs = int(epochs)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.seed = int(seed)
        self.classes_ = np.arange(N_CLASSES, dtype=np.int64)
        self._torch = None
        self._network = None

    def _build(self):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise RuntimeError("PyTorch is optional; install modeling/rq3/requirements.txt to train the Q GRU model") from exc
        torch.manual_seed(self.seed)

        class Network(nn.Module):
            def __init__(network_self, input_size, hidden_size):
                super().__init__()
                network_self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
                network_self.classifier = nn.Linear(hidden_size, N_CLASSES)

            def forward(network_self, values, sequence_mask):
                output, _ = network_self.gru(values)
                lengths = sequence_mask.sum(dim=1).clamp(min=1).long() - 1
                selected = output[torch.arange(output.shape[0], device=output.device), lengths]
                return network_self.classifier(selected)

        self._torch = torch
        self._network = Network(self.input_size, self.hidden_size)

    def fit(self, x, sequence_mask, y, *, validation_data):
        if self._network is None:
            self._build()
        torch = self._torch
        x = np.asarray(x, dtype=np.float32)
        sequence_mask = np.asarray(sequence_mask, dtype=bool)
        y = np.asarray(y, dtype=np.int64)
        x_valid, mask_valid, y_valid = validation_data
        x_valid = np.asarray(x_valid, dtype=np.float32)
        mask_valid = np.asarray(mask_valid, dtype=bool)
        y_valid = np.asarray(y_valid, dtype=np.int64)
        if x.ndim != 3 or x.shape[2] != self.input_size or sequence_mask.shape != x.shape[:2]:
            raise ValueError("training sequence input/mask shape mismatch")
        if x_valid.ndim != 3 or x_valid.shape[2] != self.input_size or mask_valid.shape != x_valid.shape[:2]:
            raise ValueError("validation sequence input/mask shape mismatch")
        if y.shape != (len(x),) or y_valid.shape != (len(x_valid),) or not len(x_valid):
            raise ValueError("GRU needs labels for non-empty train and validation sequences")
        device = torch.device("cpu")
        net = self._network.to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.learning_rate)
        loss_fn = torch.nn.CrossEntropyLoss()
        x_tensor = torch.as_tensor(x, device=device)
        mask_tensor = torch.as_tensor(sequence_mask, device=device)
        y_tensor = torch.as_tensor(y, device=device)
        xv_tensor = torch.as_tensor(x_valid, device=device)
        mv_tensor = torch.as_tensor(mask_valid, device=device)
        yv_tensor = torch.as_tensor(y_valid, device=device)
        best_loss = float("inf")
        best_state = None
        stale = 0
        generator = torch.Generator(device=device).manual_seed(self.seed)
        self.validation_loss_history_ = []

        for _ in range(self.epochs):
            net.train()
            order = torch.randperm(len(x_tensor), generator=generator)
            for indices in order.split(self.batch_size):
                optimizer.zero_grad()
                logits = net(x_tensor[indices], mask_tensor[indices])
                loss = loss_fn(logits, y_tensor[indices])
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.no_grad():
                val_logits = net(xv_tensor, mv_tensor)
                val_loss = float(loss_fn(val_logits, yv_tensor).item())
            self.validation_loss_history_.append(val_loss)
            if val_loss < best_loss - 1e-7:
                best_loss = val_loss
                best_state = {key: value.detach().clone() for key, value in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self._network = net
        return self

    def predict_proba(self, x, sequence_mask) -> np.ndarray:
        if self._network is None:
            raise RuntimeError("GRU is not fit")
        torch = self._torch
        self._network.eval()
        with torch.no_grad():
            logits = self._network(
                torch.as_tensor(np.asarray(x, dtype=np.float32)),
                torch.as_tensor(np.asarray(sequence_mask, dtype=bool)),
            )
            return torch.softmax(logits, dim=1).cpu().numpy()

