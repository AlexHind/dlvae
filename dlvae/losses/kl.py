import torch

def kl_divergence(mu, logvar):
    """
    KL(q(z|x) || p(z)) for diagonal Gaussians.
    """
    return -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=-1,
    )

