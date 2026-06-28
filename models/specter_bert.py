from torch import nn
from transformers import AutoModel


class SpecterBert(nn.Module):
    def __init__(self):
        super(SpecterBert, self).__init__()
        self.name = "specter_bert"
        self.checkpoint_path = "checkpoints/results_bert.ckpt"
        self.model = AutoModel.from_pretrained("bert-large-uncased")

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return x.last_hidden_state[:, 0, :]