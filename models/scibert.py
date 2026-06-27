from torch import nn
from transformers import AutoModel

class SciBert(nn.Module):
    def __init__(self):
        super(SciBert, self).__init__()
        self.name = "scibert"
        self.model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return x.last_hidden_state[:, 0, :]