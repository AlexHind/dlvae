import torch
import torch.nn as nn
import torch.nn.functional as F

from dlvae.models.encoder import StaticEncoder, DynamicEncoder
from dlvae.models.decoder import LongitudinalDecoder
from dlvae.losses.disentanglement import covariance_penalty
from dlvae.losses.monotonicity import monotonicity_penalty


class DisentangledLongitudinalVAE(nn.Module):
    def __init__(
        self,
        input_dim,
        z_static_dim,
        z_dynamic_dim,
        hidden_dim,
        time_dim,
        beta_kl=1.0,
        beta_indep=1.0,
        beta_mono=0.0,
    ):
        super().__init__()

        self.beta_kl = beta_kl
        self.beta_indep = beta_indep
        self.beta_mono = beta_mono

        self.encoder_static = StaticEncoder(
            input_dim, z_static_dim, hidden_dim
        )
        self.encoder_dynamic = DynamicEncoder(
            input_dim, z_dynamic_dim, hidden_dim
        )
        self.decoder = LongitudinalDecoder(
            z_static_dim, z_dynamic_dim, hidden_dim, time_dim, input_dim
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, t):
        """
        x: (B, T, D)
        t: (B, T, 1)
        """

        # Encode
        mu_s, logvar_s = self.encoder_static(x)
        mu_d, logvar_d = self.encoder_dynamic(x, t)

        z_s = self.reparameterize(mu_s, logvar_s)
        z_d = self.reparameterize(mu_d, logvar_d)

        # Decode
        x_hat = self.decoder(z_s, z_d, t)

        # ---------- Losses ----------
        recon_loss = F.mse_loss(x_hat, x, reduction="mean")

        kl_s = -0.5 * torch.mean(
            1 + logvar_s - mu_s.pow(2) - logvar_s.exp()
        )
        kl_d = -0.5 * torch.mean(
            1 + logvar_d - mu_d.pow(2) - logvar_d.exp()
        )

        indep_loss = covariance_penalty(z_s, z_d)

        total_loss = (
            recon_loss
            + self.beta_kl * (kl_s + kl_d)
            + self.beta_indep * indep_loss
        )

        mono_loss = torch.tensor(0.0, device=x.device)
        if self.beta_mono > 0.0:
            mono_loss = monotonicity_penalty(
                self.decoder, z_s, z_d, t
            )
            total_loss = total_loss + self.beta_mono * mono_loss

        return {
            "loss": total_loss,
            "recon": recon_loss.detach(),
            "kl_s": kl_s.detach(),
            "kl_d": kl_d.detach(),
            "indep": indep_loss.detach(),
            "mono": mono_loss.detach(),
            "z_s": z_s.detach(),
            "z_d": z_d.detach(),
            "x_hat": x_hat.detach(),
        }
