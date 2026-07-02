import torch
import torch.nn.functional as F
from torch import nn


class TripletLoss(nn.Module):

    def __init__(self, margin=1.0):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, query, positive, negative):
        distance_positive = F.pairwise_distance(query, positive)
        distance_negative = F.pairwise_distance(query, negative)
        losses = F.relu(distance_positive - distance_negative + self.margin)

        return losses.mean()
