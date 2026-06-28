import torch
import torch.nn.functional as F
from torch import nn

class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.05):
        super().__init__()
        self.temperature = temperature

    def forward(self, h1, h2):
        h1 = F.normalize(h1, p=2, dim=-1)
        h2 = F.normalize(h2, p=2, dim=-1)

        sim_matrix = torch.matmul(h1, h2.T) / self.temperature
        labels = torch.arange(h1.size(0), device=h1.device)
        loss = F.cross_entropy(sim_matrix, labels)
        return loss