from torch import nn
from transformers import AutoModel

# SciNCL: Neighborhood Contrastive Learning for Scientific Document Representations with Citation Embeddings
class SciNCL(nn.Module):
    def __init__(self):
        super(SciNCL, self).__init__()
        self.name = "scincl"
        self.model = AutoModel.from_pretrained("malteos/scincl")

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return x.last_hidden_state[:, 0, :]