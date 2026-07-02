from torch import nn
from transformers import AutoModel

# SciCSE: Simple Contrastive Learning of Scientific Paper Embeddings
class SciCSE(nn.Module):
    def __init__(self):
        super(SciCSE, self).__init__()
        self.name = "scicse"
        self.checkpoint_path = "checkpoints/results_scicse.ckpt"
        self.model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # behaviour from SimCSE
        if self.training:
            return x.pooler_output
        return x.last_hidden_state[:, 0, :]
