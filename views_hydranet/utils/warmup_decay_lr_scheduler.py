from torch.optim.lr_scheduler import _LRScheduler


class WarmupDecayLearningRateScheduler(_LRScheduler):
    """In step k the rate is ``d**-0.5 * min(k**-0.5, k * warmup_steps**-1.5)``.

    That rate is given to the parameter groups the optimizer had when this scheduler was built
    (the network's weights). A group added to the optimizer afterwards keeps the rate it was added
    with: `make()` adds the loss balancer's own parameters that way, at the config's
    ``learning_rate``.

    One rate is returned per parameter group, in every case (#785). Until then only the groups
    known at construction got one, and the base class paired rates with groups by `zip`: older
    torch (2.6) silently left a later group alone, which is the behaviour kept here; newer torch
    (seen with 2.16) pairs them strictly and raised ``ValueError`` at the first step.
    """

    def __init__(self, optimizer, d, warmup_steps, last_epoch=-1):
        self.d = d
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step_num = self.last_epoch + 1
        scale = self.d ** (-0.5)
        lr = scale * min(step_num ** (-0.5), step_num * self.warmup_steps ** (-1.5))
        added_later = self.optimizer.param_groups[len(self.base_lrs) :]
        return [lr] * len(self.base_lrs) + [group["lr"] for group in added_later]
