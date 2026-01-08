# Disentangled Longitudinal VAE (DL-VAE)
A PyTorch framework for unsupervised learning of patient trajectories from longitudinal data, with explicit disentanglement of static (baseline) and dynamic (time-varying) latent factors.

DL-VAE is designed for patient-reported outcomes (PROs), clinical biomarkers, and other longitudinal measurements, enabling trajectory clustering, visualization, and downstream prediction (e.g. time-to-event).

# Key Features
Disentangled latent structure
z_static: baseline patient phenotype
z_dynamic(t): longitudinal disease or response trajectory

# Trajectory-aware clustering
Improver / stable / detiorater discovery

# Built-in losses
Reconstruction (Gaussian)
KL divergence
Static–dynamic independence
Monotonicity / directional constraints
