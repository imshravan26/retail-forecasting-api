import torch
import torch.nn as nn
import numpy as np
import pickle


class LSTMForecaster(nn.Module):
    def __init__(self, input_size=15, hidden_size=128,
                 num_layers=2, output_size=7, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :]))


def load_model(model_path='best_lstm_model.pth',
               scalers_path='scalers.pkl'):
    model = LSTMForecaster()
    model.load_state_dict(
        torch.load(model_path, map_location='cpu')
    )
    model.eval()
    with open(scalers_path, 'rb') as f:
        scalers = pickle.load(f)
    return model, scalers


def predict(model, scalers, store_id, sequence):
    """
    sequence : numpy array shape (30, 15)
    returns  : list of 7 predicted sales values in real units
    """
    scaler      = scalers[store_id]
    x           = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred_scaled = model(x).numpy()[0]
    pred_real = scaler.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).flatten()
    return [round(float(v), 2) for v in pred_real]