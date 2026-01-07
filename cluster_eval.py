import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from dlvae.models.dlvae import DisentangledLongitudinalVAE
from dlvae.datasets.dataclass import LongitudinalPRODataset
from torch.utils.data import DataLoader

# --------------------
# Config
# --------------------
checkpoint_path = "checkpoints/dlvae.pt"
batch_size = 64
n_clusters = 3
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------
# Dataset & loader
# --------------------

X = np.load("X.npy")  # (N, T, D)
timepoints = np.load("t.npy")  # (T,)

dataset = LongitudinalPRODataset(X, timepoints)

dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    drop_last=True,
)

# --------------------
# Load model
# --------------------
checkpoint = torch.load(checkpoint_path, map_location=device)
model = DisentangledLongitudinalVAE(**checkpoint["config"])
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()


# --------------------
# Extract latents
# --------------------
def extract_latents(model, dataloader, pool_dynamic=True):
    """
    Extract static and dynamic latents from model.

    Parameters
    ----------
    pool_dynamic : bool
        If True, pools dynamic latent over time to 2D.
        If False, keeps full trajectory for flattening.

    Returns
    -------
    z_s : np.ndarray, (N, z_s_dim)
    z_d : np.ndarray, (N, T, z_d_dim) or (N, z_d_dim) if pooled
    x_all : np.ndarray, original PROs, (N, T, D)
    t_all : np.ndarray, timepoints, (N, T, 1)
    """
    z_static = []
    z_dynamic = []
    x_all = []
    t_all = []

    with torch.no_grad():
        for x, t in dataloader:
            x = x.to(device)
            t = t.to(device)
            outputs = model(x, t)

            z_static.append(outputs["z_s"])
            if pool_dynamic:
                z_dynamic.append(outputs["z_d"].mean(dim=1))  # pool over time
            else:
                z_dynamic.append(outputs["z_d"])  # keep full trajectory
            x_all.append(x)
            t_all.append(t)

    z_s = torch.cat(z_static).cpu().numpy()
    z_d = torch.cat(z_dynamic).cpu().numpy()
    x_all = torch.cat(x_all).cpu().numpy()
    t_all = torch.cat(t_all).cpu().numpy()
    return z_s, z_d, x_all, t_all


# --------------------
# Extract latents (keep full dynamic for clustering)
# --------------------
z_s, z_d, x_all, t_all = extract_latents(model, dataloader, pool_dynamic=False)
print("z_static:", z_s.shape, "z_dynamic:", z_d.shape)
B, T, D = z_d.shape

# --------------------
# Flatten dynamic latent and combine with static
# --------------------
z_d_flat = z_d.reshape(B, T * D)
X = np.concatenate([z_s, z_d_flat], axis=1)
print("Clustering input shape:", X.shape)

# --------------------
# KMeans clustering
# --------------------
kmeans = KMeans(n_clusters=n_clusters, random_state=0)
clusters = kmeans.fit_predict(X)
print("Cluster counts:", np.bincount(clusters))

# --------------------
# PCA scatter of dynamic latent (flattened)
# --------------------
pca = PCA(n_components=2)
z_2d = pca.fit_transform(X)


plt.figure(figsize=(6, 5))
for c in range(n_clusters):
    mask = clusters == c
    plt.scatter(z_2d[mask, 0], z_2d[mask, 1], label=f"Cluster {c}", alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA of static + dynamic latent (flattened dynamic)")
plt.legend()
plt.tight_layout()
plt.show()

# --------------------
# Mean trajectory per cluster
# --------------------
plt.figure(figsize=(8, 5))
for c in range(n_clusters):
    mask = clusters == c
    mean_traj = x_all[mask].mean(axis=0)  # (T, D)
    plt.plot(range(T), mean_traj[:, 0], label=f"Cluster {c}")  # first PRO
plt.xlabel("Timepoint")
plt.ylabel("PRO value")
plt.title("Mean trajectory per cluster (first PRO)")
plt.legend()
plt.tight_layout()
plt.show()

# --------------------
# Spaghetti plots: individual patients per cluster
# --------------------
plt.figure(figsize=(10, 6))
for c in range(n_clusters):
    mask = clusters == c
    for i in range(min(5, mask.sum())):  # plot up to 5 patients per cluster
        plt.plot(range(T), x_all[mask][i][:, 0], alpha=0.5)
plt.xlabel("Timepoint")
plt.ylabel("PRO value")
plt.title("Individual patient trajectories (spaghetti plot, first PRO)")
plt.tight_layout()
plt.show()