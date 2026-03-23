import numpy as np
import pandas as pd

from signal_generator import generate_bpsk, generate_qpsk
from channel_model import add_awgn

samples = []
labels = []

def iq_features(sig):
    # stack real (I) and imag (Q) -> length 256 for 128 symbols
    return np.concatenate([sig.real, sig.imag])

# BPSK

for _ in range(2000):
    sig = generate_bpsk(128).astype(np.complex128)  # ensure complex
    sig = add_awgn(sig, snr_db=10)
    samples.append(iq_features(sig))
    labels.append("BPSK")

# QPSK
for _ in range(2000):
    sig = generate_qpsk(128)
    sig = add_awgn(sig, snr_db=10)
    samples.append(iq_features(sig))
    labels.append("QPSK")

df = pd.DataFrame(samples)
df["label"] = labels

df.to_csv("data/signal_dataset.csv", index=False)
print("Dataset recreated with I/Q features.")
