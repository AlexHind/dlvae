import torch.nn as nn

class BaseLongitudinalVAE(nn.Module):
    """
    Abstract base class for longitudinal VAEs.
    """

    def encode(self, x):
        raise NotImplementedError

    def decode(self, *args, **kwargs):
        raise NotImplementedError

    def forward(self, *args, **kwargs):
        raise NotImplementedError