from torch.utils.data import Dataset
import torch
import numpy as np

class LongitudinalPRODataset(Dataset):
    """
    Dataset for longitudinal PRO data.

    Returns:
        x : (T, D)
        t : (T,)
    """

    def __init__(self, X, t):
        """
        Parameters
        ----------
        X : np.ndarray or torch.Tensor
            Shape (N, T, D)
        t : np.ndarray or torch.Tensor
            Shape (T,) or (N, T)
        """
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
        if isinstance(t, np.ndarray):
            t = torch.tensor(t, dtype=torch.float32)

        self.X = X
        self.t = t

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]

        if self.t.ndim == 1:
            t = self.t
        else:
            t = self.t[idx]

        return x, t