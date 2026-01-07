import torch
import torch.nn as nn

class StaticEncoder(nn.Module):
    """
    Static (time-invariant) encoder.

    Maps a longitudinal sequence x_{1:T} to a single
    patient-level latent z_static.
    """

    def __init__(
        self,
        input_dim: int,
        z_dim: int,
        hidden_dim: int,
    ):
        """
        Parameters
        ----------
        input_dim : int
            Number of observed features (PROs / biomarkers)
        z_dim : int
            Dimensionality of static latent
        hidden_dim : int
            Hidden layer width
        """
        super().__init__()

        self.input_dim = input_dim
        self.z_dim = z_dim

        # Shared per-timepoint encoder
        self.phi = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Aggregation over time
        self.pool = torch.mean

        # Latent parameter heads
        self.mu = nn.Linear(hidden_dim, z_dim)
        self.logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, x: torch.Tensor):
        """
        Parameters
        ----------
        x : Tensor
            Shape (B, T, D)

        Returns
        -------
        mu : Tensor
            Shape (B, z_dim)
        logvar : Tensor
            Shape (B, z_dim)
        """

        B, T, D = x.shape

        # Encode each timepoint independently
        h = self.phi(x.view(B * T, D))      # (B*T, H)
        h = h.view(B, T, -1)                # (B, T, H)

        # Pool over time
        h_pool = self.pool(h, dim=1)        # (B, H)

        # Latent distribution
        mu = self.mu(h_pool)                # (B, z_dim)
        logvar = self.logvar(h_pool)        # (B, z_dim)

        return mu, logvar


class DynamicEncoder(nn.Module):
    """
    Dynamic (time-dependent) encoder.

    Maps a longitudinal sequence x_{1:T} and timepoints t_{1:T} 
    to a dynamic latent z_dynamic(t) for each patient and timepoint.
    """

    def __init__(
        self,
        input_dim: int,
        z_dim: int,
        hidden_dim: int,
        time_emb_dim: int = 16,
    ):
        """
        Parameters
        ----------
        input_dim : int
            Number of observed features (PROs / biomarkers)
        z_dim : int
            Dimensionality of dynamic latent
        hidden_dim : int
            Hidden layer width
        time_emb_dim : int
            Optional embedding size for continuous time
        """
        super().__init__()

        self.input_dim = input_dim
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.time_emb_dim = time_emb_dim

        # Embed time (optional, helps neural nets learn smooth trajectories)
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.ReLU(),
        )

        # Encoder for each (x_t, t)
        self.phi = nn.Sequential(
            nn.Linear(input_dim + time_emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Latent heads
        self.mu = nn.Linear(hidden_dim, z_dim)
        self.logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        """
        Parameters
        ----------
        x : Tensor
            Shape (B, T, D)
        t : Tensor
            Shape (B, T, 1)  continuous timepoints

        Returns
        -------
        mu : Tensor
            Shape (B, T, z_dim)
        logvar : Tensor
            Shape (B, T, z_dim)
        """

        B, T, D = x.shape

        # Embed time
        t_emb = self.time_embed(t.view(B * T, 1))  # (B*T, time_emb_dim)

        # Flatten features
        x_flat = x.view(B * T, D)                  # (B*T, D)
        h_in = torch.cat([x_flat, t_emb], dim=-1)  # (B*T, D + time_emb_dim)

        # Encode
        h = self.phi(h_in)                         # (B*T, H)

        # Latent parameters
        mu = self.mu(h).view(B, T, self.z_dim)        # (B, T, z_dim)
        logvar = self.logvar(h).view(B, T, self.z_dim) # (B, T, z_dim)

        return mu, logvar