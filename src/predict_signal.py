import torch
import torch.nn as nn
import numpy as np

from signal_generator import generate_bpsk, generate_qpsk
from channel_model import add_awgn

# model structure (same as training)
model = nn.Sequential(
    nn.Linear(256,64),
    nn.ReLU(),
    nn.Linear(64,2)
)

model.load_state_dict(torch.load("models/signal_model.pth"))
model.eval()

# randomly choose signal
if np.random.rand() > 0.5:
    signal = generate_bpsk(128).astype(np.complex128)
    true_label = "BPSK"
else:
    signal = generate_qpsk(128)
    true_label = "QPSK"

signal = add_awgn(signal, snr_db=10)

features = np.concatenate([signal.real, signal.imag])
features = torch.tensor(features, dtype=torch.float32)

with torch.no_grad():
    output = model(features)
    prediction = torch.argmax(output).item()

labels = ["BPSK","QPSK"]

print("True signal:", true_label)
print("AI prediction:", labels[prediction])
