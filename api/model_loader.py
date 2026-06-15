import torch
import torch.nn as nn

CATEGORIES = [
    "Tech",
    "Food",
    "Travel",
    "Movies",
    "Sports",
    "Finance",
    "Gaming",
    "Music",
    "Education",
    "Fashion",
    "Love",
    "Romance",
    "Relationships"
]

class LSTMModel(nn.Module):

    def __init__(self, num_categories):

        super().__init__()

        self.embedding = nn.Embedding(
            num_categories,
            32
        )

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        self.fc = nn.Linear(
            64,
            num_categories
        )

    def forward(self, x):

        x = self.embedding(x)

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        return self.fc(output)


model = LSTMModel(
    len(CATEGORIES)
)

model.load_state_dict(
    torch.load(
        "artifacts/models/lstm_model.pth",
        map_location="cpu"
    )
)

model.eval()