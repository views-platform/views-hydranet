# from https://github.com/ywatanabe1989/custom_losses_pytorch/blob/master/multi_task_loss.py
# inpsired by https://arxiv.org/abs/1705.07115

import logging

import torch

logger = logging.getLogger(__name__)


class MultiTaskLoss(torch.nn.Module):
    """
    Learnable Multi-Task Loss balancer.

    Automatically weights multiple regression and classification losses using
    homoscedastic uncertainty. This allows the model to balance the relative
    contribution of different tasks without manual hyperparameter tuning.

    Paper: https://arxiv.org/abs/1705.07115

    Attributes:
        log_vars (torch.nn.Parameter): Learnable log-variance coefficients per task.
    """

    def __init__(self, is_regression, reduction="none", frozen=False):
        """
        Initializes the MultiTaskLoss balancer.

        Args:
            is_regression (torch.Tensor): Boolean tensor indicating if task i is regression.
            reduction (str): 'mean', 'sum', or 'none'. Default: 'none'.
            frozen (bool): ``freeze_multitask_balancer``. Frozen, every task's term is its loss
                unchanged (weight 1, no ``log(std)``), so the summed total is the joint negative
                log-likelihood (#752). The Kendall weighting below, with its Gaussian 1/2 on the
                regression tasks, applies only to the learnable balancer.
        """
        super(MultiTaskLoss, self).__init__()
        self.is_regression = is_regression
        self.n_tasks = len(is_regression)
        self.frozen = frozen
        self.log_vars = torch.nn.Parameter(torch.zeros(self.n_tasks), requires_grad=not frozen)
        self.reduction = reduction

    def terms(self, losses):
        """Each task's weighted term, before the reduction: ``coeff_i * L_i + log(std_i)``.

        ``forward`` is the reduction of these terms. Exposed so that a diagnostic can take the
        gradient of ONE task's term as it enters the total (the shared-trunk gradient probe in
        ``training_engine``), without copying the coefficient formula.
        """
        if len(losses) != self.n_tasks:
            err_msg = (
                f"MultiTaskLoss task count mismatch: expected {self.n_tasks} losses "
                f"(matching is_regression length), but received {len(losses)}. "
                f"Check that the model's output head count matches the loss mask."
            )

            logger.error(err_msg)

            raise ValueError(err_msg)
        if self.frozen:
            return losses
        dtype = losses.dtype
        device = losses.device
        stds = (torch.exp(self.log_vars) ** (1 / 2)).to(device).to(dtype)
        self.is_regression = self.is_regression.to(device).to(dtype)
        # Add epsilon to prevent division by zero
        eps = 1e-8
        coeffs = 1 / ((self.is_regression + 1) * (stds**2) + eps)
        return coeffs * losses + torch.log(stds + eps)

    def forward(self, losses):
        """
        Balances the input losses using learnable coefficients.

        Args:
            losses (torch.Tensor): Tensor of raw loss values from each task.

        Returns:
            torch.Tensor: Weighted and regularized combined loss.
        """
        multi_task_losses = self.terms(losses)

        if self.reduction == "sum":
            multi_task_losses = multi_task_losses.sum()
        if self.reduction == "mean":
            multi_task_losses = multi_task_losses.mean()

        return multi_task_losses
