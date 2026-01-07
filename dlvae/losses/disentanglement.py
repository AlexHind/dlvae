import torch

def covariance_penalty(z_static, z_dynamic):
    """
    Cross-covariance Frobenius norm independence loss
    """
    if z_dynamic.dim() == 3:
        z_dynamic = z_dynamic.mean(dim=1)  # (B, Zd)

    assert z_static.shape[0] == z_dynamic.shape[0], \
        f"Batch size mismatch: {z_static.shape[0]} vs {z_dynamic.shape[0]}"

    B = z_static.size(0)

    z_s = z_static - z_static.mean(dim=0, keepdim=True)
    z_d = z_dynamic - z_dynamic.mean(dim=0, keepdim=True)

    cov = (z_s.T @ z_d) / (B - 1)
    loss = torch.sum(cov ** 2)
    return loss