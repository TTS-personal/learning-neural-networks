"""
layers.py
=========
All neural-network building blocks implemented from scratch using
NumPy (CPU) or CuPy (GPU — drop-in NumPy replacement for CUDA arrays).

GPU / CPU switching
-------------------
At import time the module tries to import CuPy.  If CuPy is not
installed or no CUDA device is found, it falls back to NumPy silently.
Every function and class uses the `xp` alias so the same code runs on
both devices without change.

Activation functions
--------------------
  relu(x)              — rectified linear unit (non-linearity in encoder/decoder)
  sigmoid(x)           — used for the stop-token gate
  softmax(x, axis=-1)  — used for attention weights
  tanh(x)              — used in PostNet convolutions

Trainable layers
----------------
  Linear(in_features, out_features)
  Conv1D(in_channels, out_channels, kernel_size, stride, padding)
  LSTMCell(input_size, hidden_size)
  BatchNorm1D(num_features)
  Dropout(p)

Optimiser
---------
  Adam — maintains first and second moment estimates per parameter.
         Supports weight decay and gradient clipping.
"""

# ------------------------------------------------------------------ #
#  Backend selection: CuPy (GPU) with NumPy fallback                  #
# ------------------------------------------------------------------ #
try:
    import cupy as xp
    import cupy as cp
    # Probe with a tiny kernel to catch missing CUDA headers at import time
    # rather than crashing mid-training on the first real operation.
    xp.array([1.0], dtype=xp.float32) + 0
    _USING_GPU = True
    print("[layers] CuPy detected — using GPU backend.")
except Exception:
    import numpy as xp
    import numpy as cp
    _USING_GPU = False
    print("[layers] CuPy not available or CUDA headers missing — using CPU (NumPy) backend.")

import numpy as np   # always available for host-side operations


def is_using_gpu() -> bool:
    return _USING_GPU


def to_device(arr: np.ndarray):
    """Move a NumPy array to the active device (GPU or CPU)."""
    if _USING_GPU:
        return xp.array(arr)
    return arr


def to_numpy(arr) -> np.ndarray:
    """Move an array from device to NumPy (CPU)."""
    if _USING_GPU:
        return xp.asnumpy(arr)
    return arr


# ------------------------------------------------------------------ #
#  Activation functions (forward + backward)                          #
# ------------------------------------------------------------------ #

def relu(x):
    """ReLU: max(0, x). Used in encoder conv stack and decoder pre-net."""
    return xp.maximum(0.0, x)


def relu_grad(x):
    """Gradient of ReLU with respect to its input."""
    return (x > 0).astype(x.dtype)


def sigmoid(x):
    """
    Numerically stable sigmoid.  Used for the stop-token gate —
    outputs the probability that the current frame is the last one.
    """
    # Clamp to avoid overflow in exp for very negative values
    x = xp.clip(x, -500, 500)
    pos = x >= 0
    result = xp.where(pos, 1.0 / (1.0 + xp.exp(-x)), xp.exp(x) / (1.0 + xp.exp(x)))
    return result


def sigmoid_grad(s):
    """Gradient of sigmoid given its output s = sigmoid(x)."""
    return s * (1.0 - s)


def softmax(x, axis=-1):
    """
    Numerically stable softmax.  Used in the attention mechanism to
    produce a probability distribution over encoder output frames.
    """
    x_max = xp.max(x, axis=axis, keepdims=True)
    e_x = xp.exp(x - x_max)
    return e_x / (xp.sum(e_x, axis=axis, keepdims=True) + 1e-9)


def tanh(x):
    """Hyperbolic tangent.  Used in PostNet convolutions."""
    return xp.tanh(x)


def tanh_grad(t):
    """Gradient of tanh given its output t = tanh(x)."""
    return 1.0 - t ** 2


# ------------------------------------------------------------------ #
#  Parameter initialisation helpers                                   #
# ------------------------------------------------------------------ #

def _glorot_uniform(fan_in: int, fan_out: int, shape: tuple) -> np.ndarray:
    """Xavier/Glorot uniform initialisation."""
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, shape).astype(np.float32)


def _orthogonal(shape: tuple) -> np.ndarray:
    """Orthogonal initialisation (recommended for RNN weights)."""
    flat = np.random.randn(*shape).astype(np.float32)
    if flat.ndim == 1:
        return flat / (np.linalg.norm(flat) + 1e-8)
    u, _, vt = np.linalg.svd(flat, full_matrices=False)
    return (u if u.shape == shape else vt).reshape(shape)


# ------------------------------------------------------------------ #
#  Linear (fully-connected) layer                                     #
# ------------------------------------------------------------------ #

class Linear:
    """
    y = x @ W + b
    W : (in_features, out_features)
    b : (out_features,)

    Supports batched input of shape (*, in_features).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.in_features  = in_features
        self.out_features = out_features
        self.use_bias     = bias

        # Weights initialised with Glorot uniform, biases at zero
        W_np = _glorot_uniform(in_features, out_features, (in_features, out_features))
        self.W = to_device(W_np)
        self.b = to_device(np.zeros(out_features, dtype=np.float32)) if bias else None

        # Gradient accumulators
        self.dW = xp.zeros_like(self.W)
        self.db = xp.zeros_like(self.b) if bias else None

        # Cache for backward pass
        self._x = None

    def forward(self, x):
        """x: (..., in_features)  →  (..., out_features)"""
        self._x = x
        out = x @ self.W
        if self.use_bias:
            out = out + self.b
        return out

    def backward(self, grad_out):
        """
        Compute gradients w.r.t. weights, biases, and input.
        grad_out : same shape as forward output.
        Returns grad_x : same shape as forward input.
        """
        x = self._x
        # Flatten batch dimensions for gradient computation
        x_2d    = x.reshape(-1, self.in_features)
        grad_2d = grad_out.reshape(-1, self.out_features)

        self.dW += x_2d.T @ grad_2d
        if self.use_bias:
            self.db += grad_2d.sum(axis=0)

        grad_x = grad_out @ self.W.T
        return grad_x

    def zero_grad(self):
        self.dW[:] = 0
        if self.use_bias:
            self.db[:] = 0

    def parameters(self) -> list:
        params = [(self.W, self.dW)]
        if self.use_bias:
            params.append((self.b, self.db))
        return params

    def __call__(self, x):
        return self.forward(x)


# ------------------------------------------------------------------ #
#  Conv1D                                                             #
# ------------------------------------------------------------------ #

class Conv1D:
    """
    1-D convolution over sequences.
    Input  : (batch, in_channels, length)
    Output : (batch, out_channels, length_out)

    padding='same' pads so that output length equals input length
    (only valid when stride=1).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: str = "same",
        bias: bool = True,
    ):
        self.in_ch    = in_channels
        self.out_ch   = out_channels
        self.k        = kernel_size
        self.stride   = stride
        self.padding  = padding
        self.use_bias = bias

        # Weight: (out_ch, in_ch, k)
        W_np = _glorot_uniform(
            in_channels * kernel_size,
            out_channels * kernel_size,
            (out_channels, in_channels, kernel_size),
        )
        self.W = to_device(W_np)
        self.b = to_device(np.zeros(out_channels, dtype=np.float32)) if bias else None

        self.dW = xp.zeros_like(self.W)
        self.db = xp.zeros_like(self.b) if bias else None
        self._x_padded = None
        self._pad = 0

    def _compute_padding(self, L_in: int) -> int:
        if self.padding == "same":
            # For stride=1: pad = (k-1)//2 on each side
            return (self.k - 1) // 2
        return 0

    def forward(self, x):
        """x: (B, C_in, L)  →  (B, C_out, L_out)"""
        B, C_in, L = x.shape
        pad = self._compute_padding(L)
        self._pad = pad

        if pad > 0:
            x_pad = xp.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
        else:
            x_pad = x
        self._x_padded = x_pad

        L_in_pad = x_pad.shape[2]
        L_out = (L_in_pad - self.k) // self.stride + 1
        out = xp.zeros((B, self.out_ch, L_out), dtype=x.dtype)

        for i in range(L_out):
            start = i * self.stride
            # x_slice: (B, C_in, k)
            x_slice = x_pad[:, :, start: start + self.k]
            # W: (C_out, C_in, k) → flatten last two dims
            out[:, :, i] = xp.einsum("bck,ock->bo", x_slice, self.W)

        if self.use_bias:
            out = out + self.b[None, :, None]

        return out

    def backward(self, grad_out):
        """grad_out: (B, C_out, L_out)  →  grad_x: (B, C_in, L)"""
        B, C_out, L_out = grad_out.shape
        x_pad = self._x_padded
        grad_x_pad = xp.zeros_like(x_pad)

        for i in range(L_out):
            start = i * self.stride
            x_slice = x_pad[:, :, start: start + self.k]   # (B, C_in, k)
            g_i = grad_out[:, :, i]                         # (B, C_out)

            # dW += einsum over batch
            self.dW += xp.einsum("bo,bck->ock", g_i, x_slice)

            # grad w.r.t. x_slice
            grad_x_pad[:, :, start: start + self.k] += xp.einsum("bo,ock->bck", g_i, self.W)

        if self.use_bias:
            self.db += grad_out.sum(axis=(0, 2))

        # Remove padding
        if self._pad > 0:
            grad_x = grad_x_pad[:, :, self._pad: -self._pad]
        else:
            grad_x = grad_x_pad

        return grad_x

    def zero_grad(self):
        self.dW[:] = 0
        if self.use_bias:
            self.db[:] = 0

    def parameters(self) -> list:
        params = [(self.W, self.dW)]
        if self.use_bias:
            params.append((self.b, self.db))
        return params

    def __call__(self, x):
        return self.forward(x)


# ------------------------------------------------------------------ #
#  Batch Normalisation (1-D, over channel dimension)                  #
# ------------------------------------------------------------------ #

class BatchNorm1D:
    """
    Batch normalisation over the channel dimension of (B, C, L) tensors.
    During inference (training=False) uses running statistics.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        self.C       = num_features
        self.eps     = eps
        self.momentum = momentum
        self.training = True

        # Learnable scale (γ) and shift (β)
        self.gamma = to_device(np.ones(num_features,  dtype=np.float32))
        self.beta  = to_device(np.zeros(num_features, dtype=np.float32))

        # Running statistics (updated during training, used during inference)
        self.running_mean = to_device(np.zeros(num_features, dtype=np.float32))
        self.running_var  = to_device(np.ones(num_features,  dtype=np.float32))

        self.dgamma = xp.zeros_like(self.gamma)
        self.dbeta  = xp.zeros_like(self.beta)

        # Cache for backward
        self._x_norm = None
        self._std    = None
        self._x_mu   = None

    def forward(self, x):
        """x: (B, C, L)  →  same shape."""
        if self.training:
            # Compute mean/var over (B, L) for each channel
            mean = x.mean(axis=(0, 2), keepdims=True)   # (1, C, 1)
            var  = x.var( axis=(0, 2), keepdims=True)
            std  = xp.sqrt(var + self.eps)
            x_mu   = x - mean
            x_norm = x_mu / std

            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean.squeeze()
            self.running_var  = (1 - self.momentum) * self.running_var  + self.momentum * var.squeeze()

            self._x_norm = x_norm
            self._std    = std
            self._x_mu   = x_mu
        else:
            mean = self.running_mean[None, :, None]
            std  = xp.sqrt(self.running_var[None, :, None] + self.eps)
            x_norm = (x - mean) / std

        return self.gamma[None, :, None] * x_norm + self.beta[None, :, None]

    def backward(self, grad_out):
        """grad_out: (B, C, L)  →  grad_x: (B, C, L)."""
        B, C, L = grad_out.shape
        N = B * L
        x_norm = self._x_norm
        std    = self._std

        self.dgamma += (grad_out * x_norm).sum(axis=(0, 2))
        self.dbeta  += grad_out.sum(axis=(0, 2))

        dx_norm = grad_out * self.gamma[None, :, None]
        dvar  = (-0.5 * dx_norm * self._x_mu / (std ** 3)).sum(axis=(0, 2), keepdims=True)
        dmean = (-dx_norm / std).sum(axis=(0, 2), keepdims=True) + dvar * (-2 * self._x_mu).mean(axis=(0, 2), keepdims=True)
        grad_x = dx_norm / std + dvar * 2 * self._x_mu / N + dmean / N

        return grad_x

    def zero_grad(self):
        self.dgamma[:] = 0
        self.dbeta[:]  = 0

    def parameters(self) -> list:
        return [(self.gamma, self.dgamma), (self.beta, self.dbeta)]

    def __call__(self, x):
        return self.forward(x)


# ------------------------------------------------------------------ #
#  LSTM Cell                                                          #
# ------------------------------------------------------------------ #

class LSTMCell:
    """
    Single LSTM time step.

    Gates computed as:
      [i, f, g, o] = sigmoid/tanh( [x, h] @ W + b )
    where:
      i = input gate   (sigmoid)
      f = forget gate  (sigmoid)
      g = cell gate    (tanh)
      o = output gate  (sigmoid)

    Args:
        input_size  : dimension of input x
        hidden_size : dimension of hidden state h and cell state c
    """

    def __init__(self, input_size: int, hidden_size: int):
        self.input_size  = input_size
        self.hidden_size = hidden_size
        D = input_size + hidden_size
        H = hidden_size

        # Combined weight for all 4 gates: (D, 4H)
        W_np = _orthogonal((D, 4 * H))
        self.W = to_device(W_np)
        self.b = to_device(np.zeros(4 * H, dtype=np.float32))

        self.dW = xp.zeros_like(self.W)
        self.db = xp.zeros_like(self.b)

        # Backward cache
        self._cache = None

    def forward(self, x, h_prev, c_prev):
        """
        x      : (B, input_size)
        h_prev : (B, hidden_size)
        c_prev : (B, hidden_size)
        Returns h_next, c_next of same batch shape.
        """
        xh = xp.concatenate([x, h_prev], axis=-1)   # (B, D)
        gates = xh @ self.W + self.b                  # (B, 4H)

        H = self.hidden_size
        i = sigmoid(gates[:, 0*H: 1*H])
        f = sigmoid(gates[:, 1*H: 2*H])
        g = tanh(   gates[:, 2*H: 3*H])
        o = sigmoid(gates[:, 3*H: 4*H])

        c_next = f * c_prev + i * g
        h_next = o * tanh(c_next)

        self._cache = (xh, i, f, g, o, c_prev, c_next, h_next)
        return h_next, c_next

    def backward(self, dh_next, dc_next):
        """
        Backprop through one LSTM step.
        Returns (dx, dh_prev, dc_prev).
        """
        xh, i, f, g, o, c_prev, c_next, h_next = self._cache
        H = self.hidden_size

        tanh_c = tanh(c_next)
        do = dh_next * tanh_c
        dc_next = dc_next + dh_next * o * tanh_grad(tanh_c)
        df = dc_next * c_prev
        di = dc_next * g
        dg = dc_next * i
        dc_prev = dc_next * f

        # Gate pre-activation gradients
        di_pre = di * sigmoid_grad(i)
        df_pre = df * sigmoid_grad(f)
        dg_pre = dg * tanh_grad(g)
        do_pre = do * sigmoid_grad(o)

        dgates = xp.concatenate([di_pre, df_pre, dg_pre, do_pre], axis=-1)  # (B, 4H)

        self.dW += xh.T @ dgates
        self.db += dgates.sum(axis=0)

        dxh = dgates @ self.W.T
        dx     = dxh[:, :self.input_size]
        dh_prev = dxh[:, self.input_size:]

        return dx, dh_prev, dc_prev

    def zero_grad(self):
        self.dW[:] = 0
        self.db[:] = 0

    def parameters(self) -> list:
        return [(self.W, self.dW), (self.b, self.db)]

    def __call__(self, x, h, c):
        return self.forward(x, h, c)


# ------------------------------------------------------------------ #
#  Dropout                                                            #
# ------------------------------------------------------------------ #

class Dropout:
    """
    Inverted dropout.  During training, each element is zeroed with
    probability p and scaled by 1/(1-p).  During inference, no-op.
    """

    def __init__(self, p: float = 0.5):
        self.p = p
        self.training = True
        self._mask = None

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        self._mask = (xp.random.rand(*x.shape) > self.p).astype(x.dtype) / (1.0 - self.p)
        return x * self._mask

    def backward(self, grad_out):
        if not self.training or self.p == 0:
            return grad_out
        return grad_out * self._mask

    def __call__(self, x):
        return self.forward(x)


# ------------------------------------------------------------------ #
#  Adam optimiser                                                     #
# ------------------------------------------------------------------ #

class Adam:
    """
    Adam optimiser (Kingma & Ba, 2015).
    Maintains first (m) and second (v) moment estimates per parameter.

    Args:
        params        : list of (weight, grad) tuples from layer.parameters()
        lr            : learning rate (default 1e-3)
        beta1         : exponential decay for first moment (default 0.9)
        beta2         : exponential decay for second moment (default 0.999)
        eps           : numerical stability epsilon (default 1e-8)
        weight_decay  : L2 regularisation coefficient (default 0.0)
        clip_norm     : global gradient norm clipping (None = disabled)
    """

    def __init__(
        self,
        params: list,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        clip_norm: float | None = 1.0,
    ):
        self.params       = params   # list of (W, dW) pairs
        self.lr           = lr
        self.beta1        = beta1
        self.beta2        = beta2
        self.eps          = eps
        self.weight_decay = weight_decay
        self.clip_norm    = clip_norm
        self.t            = 0        # step counter

        # Moment buffers initialised to zero
        self.m = [xp.zeros_like(w) for w, _ in params]
        self.v = [xp.zeros_like(w) for w, _ in params]

    def step(self):
        """Apply one Adam update step to all parameters."""
        self.t += 1
        t = self.t

        # Optional: global gradient-norm clipping
        if self.clip_norm is not None:
            total_norm = xp.sqrt(sum(xp.sum(dw ** 2) for _, dw in self.params))
            clip_coef  = self.clip_norm / (float(total_norm) + 1e-6)
            if clip_coef < 1.0:
                for _, dw in self.params:
                    dw *= clip_coef

        for i, (w, dw) in enumerate(self.params):
            if self.weight_decay > 0:
                dw = dw + self.weight_decay * w

            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * dw
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * dw ** 2

            # Bias-corrected estimates
            m_hat = self.m[i] / (1 - self.beta1 ** t)
            v_hat = self.v[i] / (1 - self.beta2 ** t)

            w -= self.lr * m_hat / (xp.sqrt(v_hat) + self.eps)

    def zero_grad(self, layers: list):
        """Zero all gradient accumulators in the given layers."""
        for layer in layers:
            if hasattr(layer, "zero_grad"):
                layer.zero_grad()


if __name__ == "__main__":
    # Smoke tests
    print("=== Linear ===")
    lin = Linear(4, 8)
    x   = to_device(np.random.randn(2, 4).astype(np.float32))
    y   = lin(x)
    print(f"  forward  : {to_numpy(x).shape} → {to_numpy(y).shape}")
    dy  = xp.ones_like(y)
    dx  = lin.backward(dy)
    print(f"  backward : {to_numpy(dy).shape} → {to_numpy(dx).shape}")

    print("=== Conv1D ===")
    conv = Conv1D(8, 16, kernel_size=3)
    x2   = to_device(np.random.randn(2, 8, 20).astype(np.float32))
    y2   = conv(x2)
    print(f"  forward  : {to_numpy(x2).shape} → {to_numpy(y2).shape}")

    print("=== LSTMCell ===")
    cell   = LSTMCell(8, 16)
    x3     = to_device(np.random.randn(2, 8).astype(np.float32))
    h0, c0 = to_device(np.zeros((2, 16), np.float32)), to_device(np.zeros((2, 16), np.float32))
    h1, c1 = cell(x3, h0, c0)
    print(f"  forward  : x{to_numpy(x3).shape} → h{to_numpy(h1).shape}")

    print("=== Activations ===")
    a = to_device(np.array([-1.0, 0.0, 1.0], np.float32))
    print(f"  relu    : {to_numpy(relu(a))}")
    print(f"  sigmoid : {to_numpy(sigmoid(a))}")
    print(f"  softmax : {to_numpy(softmax(a))}")
    print("All layer tests passed.")
