import torch
from torch import nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    """
    Triplet loss: copied and adapted from  https://github.com/allenai/specter/blob/673346f9f76bcf422b38e0d1b448ef4414bcd4df/specter/model.py#L159 without any change
    """
    def __init__(self, margin=1.0, reduction='mean'):
        """
        Args:
            margin: margin (float, optional): Default: `1`.
            distance: `l2-norm`
            reduction (string, optional): Specifies the reduction to apply to the output:
                'none' | 'mean' | 'sum'. 'none': no reduction will be applied,
                'mean': the sum of the output will be divided by the number of
                elements in the output, 'sum': the output will be summed. Note: :attr:`size_average`
                and :attr:`reduce` are in the process of being deprecated, and in the meantime,
                specifying either of those two args will override :attr:`reduction`. Default: 'mean'
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, query, positive, negative):
        distance_positive = F.pairwise_distance(query, positive)
        distance_negative = F.pairwise_distance(query, negative)
        losses = F.relu(distance_positive - distance_negative + self.margin)

        if self.reduction == 'mean':
            return losses.mean()
        elif self.reduction == 'sum':
            return losses.sum()
        elif self.reduction == 'none':
            return losses
        else:
            raise TypeError(f"Unrecognized option for `reduction`:{self.reduction}")


class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.05):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature

    def forward(self, h1, h2, negative_mask=None):
        """
        Args:
            h1 (torch.Tensor): First dropout view embeddings, shape (N, hidden_dim).
            h2 (torch.Tensor): Second dropout view embeddings of the same inputs,
                shape (N, hidden_dim). h1[i] and h2[i] are positives.
            negative_mask (torch.Tensor, optional): Boolean mask of shape (N, N).
                True keeps a pair in the denominator; False removes pairs that should
                not be negatives, such as the same paper or known positive papers.
                The diagonal is always kept as the positive pair.
        """
        h1 = F.normalize(h1, p=2, dim=-1)
        h2 = F.normalize(h2, p=2, dim=-1)

        sim_matrix = torch.matmul(h1, h2.T) / self.temperature

        labels = torch.arange(h1.size(0), device=h1.device)

        if negative_mask is not None:
            allowed_mask = negative_mask.to(device=sim_matrix.device, dtype=torch.bool).clone()
            allowed_mask.fill_diagonal_(True)

            sim_matrix = sim_matrix.masked_fill(
                ~allowed_mask,
                torch.finfo(sim_matrix.dtype).min,
            )

        loss = F.cross_entropy(sim_matrix, labels)

        return loss