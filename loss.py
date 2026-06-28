import torch
import torch.nn.functional as F
from torch import nn


class TripletLoss(nn.Module):
    """
    Triplet loss: copied and adapted from  https://github.com/allenai/specter/blob/673346f9f76bcf422b38e0d1b448ef4414bcd4df/specter/model.py#L159 without any change
    """
    def __init__(self, margin=1.0):
        """
        Args:
            margin: margin (float, optional): Default: `1`.
            distance: `l2-norm`
        """
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, query, positive, negative):
        distance_positive = F.pairwise_distance(query, positive)
        distance_negative = F.pairwise_distance(query, negative)
        losses = F.relu(distance_positive - distance_negative + self.margin)

        return losses.mean()


class SpecterDropoutConsistencyLoss(nn.Module):

    def __init__(self, margin=1.0, lambda_consistency=0.05, distance_metric="l2"):
        super().__init__()

        if distance_metric not in {"l2", "normalized_cosine"}:
            raise ValueError(f"distance_metric must be 'l2' or 'normalized_cosine', got: {distance_metric}")

        self.margin = margin
        self.lambda_consistency = lambda_consistency
        self.distance_metric = distance_metric

    def distance(self, x, y):
        if self.distance_metric == "l2":
            return F.pairwise_distance(x, y, p=2)

        if self.distance_metric == "normalized_cosine":
            x = F.normalize(x, p=2, dim=1)
            y = F.normalize(y, p=2, dim=1)
            return 1.0 - F.cosine_similarity(x, y, dim=1)

        raise RuntimeError("Invalid distance metric")

    def forward(self, query, positive, negative, query_prime, positive_prime, negative_prime):
        distance_positive = self.distance(query, positive)
        distance_negative = self.distance(query, negative)

        triplet_losses = F.relu(distance_positive - distance_negative + self.margin)

        query_consistency = self.distance(query, query_prime)
        positive_consistency = self.distance(positive, positive_prime)
        negative_consistency = self.distance(negative, negative_prime)

        consistency_losses = (query_consistency + positive_consistency + negative_consistency) / 3.0
        losses = triplet_losses + self.lambda_consistency * consistency_losses

        return losses.mean()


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
