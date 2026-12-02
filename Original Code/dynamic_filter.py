import numpy as np
from filter import LowLossFilter


class DynamicLowLossFilter(LowLossFilter):
    def __init__(self):
        super().__init__(q=5.0)
        self.baseline_cutoff = None

    def calibrate(self, pretrain_losses):
        # Establish the fixed P5 baseline
        self.baseline_cutoff = float(
            np.percentile(pretrain_losses, 5)
        )

    def select_q(self, batch_losses):
        if self.baseline_cutoff is None:
            raise RuntimeError("Dynamic filter has not been calibrated")

        # Convert batch losses into numerical values
        loss_values = np.array([
            loss.detach().item() for loss in batch_losses
        ])

        # Measure concentration of extremely low losses
        percentage = float(
            np.mean(loss_values < self.baseline_cutoff) * 100
        )

        # Dynamically adjust filtering strength
        if percentage < 0.15:
            self.q = 5.0
        elif percentage < 0.25:
            self.q = 10.0
        else:
            self.q = 20.0

        return percentage, self.q
