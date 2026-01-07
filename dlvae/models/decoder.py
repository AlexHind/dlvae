import torch
import torch.nn as nn

class LongitudinalDecoder(nn.Module):
    """
    Decoder for disentangled longitudinal VAE.

    Reconstructs PROs / biomarkers from static + dynamic latents.
    """

    def __init__(
        self,
        z_static_dim: int,
        z_dynamic_dim: int,
        hidden_dim: int,
        time_emb_dim: int,
        output_dim: int,
    ):
        """
        Parameters
        ----------
        z_static_dim : int
            Dimension of static latent
        z_dynamic_dim : int
            Dimension of dynamic latent
        hidden_dim : int
            Hidden layer width
        time_emb_dim : int
            Time embedding dimension (must match DynamicEncoder)
        output_dim : int
            Number of PRO items / biomarkers
        """
        super().__init__()

        self.z_static_dim = z_static_dim
        self.z_dynamic_dim = z_dynamic_dim
        self.hidden_dim = hidden_dim
        self.time_emb_dim = time_emb_dim
        self.output_dim = output_dim

        # Optional time embedding (same as DynamicEncoder)
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.ReLU(),
        )

        # Decoder MLP
        self.decoder_mlp = nn.Sequential(
            nn.Linear(z_static_dim + z_dynamic_dim + time_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        z_static: torch.Tensor,
        z_dynamic: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        z_static : Tensor
            Shape (B, z_static_dim)
        z_dynamic : Tensor
            Shape (B, T, z_dynamic_dim)
        t : Tensor
            Shape (B, T, 1)

        Returns
        -------
        x_hat : Tensor
            Reconstructed PROs / biomarkers
            Shape (B, T, output_dim)
        """

        B, T, _ = z_dynamic.shape

        # Repeat static latent over time
        z_s_expand = z_static.unsqueeze(1).repeat(1, T, 1)  # (B, T, z_static_dim)

        # Embed time
        t_emb = self.time_embed(t.view(B * T, 1))           # (B*T, time_emb_dim)

        # Flatten for MLP
        z_concat = torch.cat([
            z_s_expand.view(B * T, self.z_static_dim),
            z_dynamic.view(B * T, self.z_dynamic_dim),
            t_emb,
        ], dim=-1)                                          # (B*T, z_s + z_d + time_emb)

        # Decode
        x_hat_flat = self.decoder_mlp(z_concat)             # (B*T, output_dim)
        x_hat = x_hat_flat.view(B, T, self.output_dim)      # (B, T, output_dim)

        return x_hat