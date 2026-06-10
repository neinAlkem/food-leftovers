#================================================================================================================#
#   Custom AdamW optimizer implementation.

#   This module implements a simple variant of the AdamW optimizer that can be used
#   for model training when the built-in PyTorch optimizers are not required.
#================================================================================================================#

import torch


class adamW:
    """AdamW optimizer with manual parameter updates.

    This class implements the Adam update rule with decoupled weight decay.
    It stores moment estimates for each parameter and updates them each step.
    """

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        """Initialize optimizer state.

        Args:
            params: Iterable of model parameters to optimize.
            lr: Learning rate.
            beta1: Exponential decay rate for first moment estimates.
            beta2: Exponential decay rate for second moment estimates.
            eps: Small epsilon value to avoid division by zero.
            weight_decay: Weight decay coefficient applied to parameter updates.
        """
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        self.m = [torch.zeros_like(p.data) for p in self.params]
        self.v = [torch.zeros_like(p.data) for p in self.params]
        self.t = 0

    def zero_grad(self):
        """Zero all gradients for managed parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        """Perform a single optimization step.

        This updates the internal moment estimates and applies the AdamW update
        rule to each parameter tensor.
        """
        self.t += 1

        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue

                g = p.grad.data

                # Update biased first and second moment estimates.
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)

                # Compute bias-corrected estimates.
                m_hat = self.m[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)

                update = m_hat / (torch.sqrt(v_hat) + self.eps)

                # Apply update with decoupled weight decay.
                p.data -= self.lr * (update + self.weight_decay * p.data)
