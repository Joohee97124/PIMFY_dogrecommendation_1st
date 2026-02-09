# model/user_tower.py
import torch.nn as nn

class UserTower(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 128):
        super(UserTower, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.model(x)
