from torch import nn
from adapters import AutoAdapterModel


class Specter2(nn.Module):
    def __init__(self):
        super(Specter2, self).__init__()
        self.name = "specter2"
        self.model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
        self.model.load_adapter("allenai/specter2", source="hf", set_active=True)

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return x.last_hidden_state[:, 0, :]