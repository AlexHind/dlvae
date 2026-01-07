from tqdm import tqdm

class DLVAETrainer:
    def __init__(
        self,
        model,
        optimizer,
        device="cpu",
        log_every=10,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.log_every = log_every

    def train_epoch(self, dataloader, epoch):
        self.model.train()

        metrics = {
            "loss": 0.0,
            "recon": 0.0,
            "kl_s": 0.0,
            "kl_d": 0.0,
            "indep": 0.0,
            "mono": 0.0,
        }

        for x, t in dataloader:
            x = x.to(self.device)
            t = t.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(x, t)
            loss = outputs["loss"]

            loss.backward()
            self.optimizer.step()

            for k in metrics:
                metrics[k] += outputs[k].item()

        n = len(dataloader)
        metrics = {k: v / n for k, v in metrics.items()}

        if epoch % self.log_every == 0:
            print(
                f"[Epoch {epoch:03d}] "
                + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            )

        return metrics

    def fit(self, dataloader, epochs):
        history = []
        for epoch in tqdm(range(1, epochs + 1)):
            history.append(self.train_epoch(dataloader, epoch))
        return history
