import torch.nn.functional as F

def reconstruction_loss(x_hat, x):
    """
    Gaussian reconstruction loss.
    """
    loss = F.mse_loss(x_hat, x, reduction="none")
    return loss.sum(dim=[1, 2]).mean()
