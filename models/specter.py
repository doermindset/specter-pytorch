from torch import nn
from transformers import AutoModel

class Specter(nn.Module):
    def __init__(self, name = "specter", checkpoint_path= "checkpoints/results.ckpt"):
        super(Specter, self).__init__()
        self.name = name
        self.checkpoint_path = checkpoint_path
        self.model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return x.last_hidden_state[:, 0, :]  # final-layer [CLS], matches HuggingFace allenai/specter