import os
import torch
from torch.utils.data import DataLoader
import numpy as np

from dlvae.models.dlvae import DisentangledLongitudinalVAE
from dlvae.training.trainer import DLVAETrainer
from dlvae.datasets.dataclass import LongitudinalPRODataset


def main():
    # --------------------
    # Config
    # --------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    input_dim = 6          # number of PRO items / biomarkers
    z_static_dim = 4
    z_dynamic_dim = 2
    hidden_dim = 128
    time_dim = 16

    batch_size = 32
    epochs = 200
    lr = 1e-3

    beta_kl = 1.0
    beta_indep = 0
    beta_mono = 0.1

    save_dir = "checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    # --------------------
    # Dataset + loader
    # --------------------

    # Synthetic example
    N, T, D = 500, 10, 6

    timepoints = np.linspace(0, 1, T)

    # baseline severity
    z_static = np.random.randn(N, 1)

    # response phenotype: improving / stable / worsening
    z_dynamic = np.random.choice([-1, 0, 1], size=(N, 1))

    X = (
        z_static[:, None, :]
        + z_dynamic[:, None, :] * timepoints[None, :, None]
        + 0.01 * np.random.randn(N, T, D)
    )

    np.save("X.npy", X)
    np.save("t.npy", timepoints)

    dataset = LongitudinalPRODataset(X, timepoints)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )

    # --------------------
    # Model
    # --------------------
    model = DisentangledLongitudinalVAE(
        input_dim=input_dim,
        z_static_dim=z_static_dim,
        z_dynamic_dim=z_dynamic_dim,
        hidden_dim=hidden_dim,
        time_dim=time_dim,
        beta_kl=beta_kl,
        beta_indep=beta_indep,
        beta_mono=beta_mono,
    )

    # --------------------
    # Optimizer
    # --------------------
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr
    )

    # --------------------
    # Trainer
    # --------------------
    trainer = DLVAETrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        log_every=10,
    )

    # --------------------
    # Train
    # --------------------
    history = trainer.fit(
        dataloader=dataloader,
        epochs=epochs,
    )

    # --------------------
    # Save model
    # --------------------
    ckpt_path = os.path.join(save_dir, "dlvae.pt")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "input_dim": input_dim,
                "z_static_dim": z_static_dim,
                "z_dynamic_dim": z_dynamic_dim,
                "hidden_dim": hidden_dim,
                "time_dim": time_dim,
            },
        },
        ckpt_path,
    )

    print(f"Model saved to {ckpt_path}")


if __name__ == "__main__":
    main()