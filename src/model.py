import torch
from torch import nn

class FraudMLP(nn.Module):
    def __init__(self, n_features: int, hidden_width: int = 64):
        super().__init__()
        second_width = max(hidden_width // 2, 8)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_width),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_width, second_width),
            nn.ReLU(),
            nn.Linear(second_width, 1),
        )

    def forward(self, x):
        return self.net(x)

def best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")