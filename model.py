"""Shared LSTM architecture for training and inference."""
import torch


class SequenceModel(torch.nn.Module):
    """Read one SNR at a time and predict the change from the last sample."""
    def __init__(self, x):
        super().__init__()
        self.register_buffer("center", x.mean())
        self.register_buffer("scale", x.std().clamp_min(1e-6))
        self.memory = torch.nn.LSTM(1, 32, batch_first=True)
        self.output = torch.nn.Linear(32, 1)

    def forward(self, x):
        z = ((x - self.center) / self.scale).unsqueeze(-1)
        states, _ = self.memory(z)
        change = self.output(states[:, -1]).squeeze(-1)
        return x[:, -1] + self.scale * change

    @torch.no_grad()
    def predict(self, x):
        self.eval()
        return self(torch.as_tensor(x, dtype=torch.float32)).numpy()
