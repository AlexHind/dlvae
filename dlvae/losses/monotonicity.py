import torch

def monotonicity_penalty(
    decoder,
    z_static,
    z_dynamic,
    t,
    reduction: str = "mean",
):
    """
    Enforces that time evolution follows the response direction.

    Penalizes positive alignment between:
        ∂f/∂t
    and
        (∂f/∂z_dynamic) z_dynamic

    Parameters
    ----------
    decoder : nn.Module
        The longitudinal decoder f(z_s, z_d, t)
    z_static : Tensor, shape (B, z_s)
        Static latent samples
    z_dynamic : Tensor, shape (B, z_d)
        Dynamic latent samples
    t : Tensor, shape (B, T)
        Timepoints
    reduction : str
        'mean' or 'sum'

    Returns
    -------
    penalty : Tensor
        Scalar monotonicity penalty
    """

    B, T = t.shape
    device = t.device

    # Require gradients
    t = t.clone().detach().requires_grad_(True)
    z_dynamic = z_dynamic.clone().detach().requires_grad_(True)

    # Decode
    x = decoder(z_static, z_dynamic, t)  # (B, T, D)

    # ---- Compute ∂f / ∂t ----
    grad_t = torch.autograd.grad(
        outputs=x,
        inputs=t,
        grad_outputs=torch.ones_like(x),
        create_graph=True,
        retain_graph=True,
    )[0]  # (B, T)

    # Lift to data space by summing over time dimension
    grad_t = grad_t.unsqueeze(-1)  # (B, T, 1)

    # ---- Compute ∂f / ∂z_dynamic ----
    grad_z = torch.autograd.grad(
        outputs=x,
        inputs=z_dynamic,
        grad_outputs=torch.ones_like(x),
        create_graph=True,
        retain_graph=True,
    )[0]  # (B, z_d)

    # Project into data space
    response_direction = grad_z.unsqueeze(1)  # (B, 1, z_d)

    # ---- Alignment ----
    # Compute dot product in data space
    alignment = (grad_t * response_direction).sum(dim=[1, 2])

    # Penalize positive alignment (worsening)
    penalty = torch.relu(alignment)

    if reduction == "mean":
        return penalty.mean()
    elif reduction == "sum":
        return penalty.sum()
    else:
        raise ValueError(f"Invalid reduction: {reduction}")
