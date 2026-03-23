import matplotlib.pyplot as plt
from signal_generator import generate_qpsk
from channel_model import add_awgn

signal = generate_qpsk(1000)
noisy = add_awgn(signal, snr_db=5)

plt.figure(figsize=(6,6))
plt.scatter(noisy.real, noisy.imag, alpha=0.5)

plt.title("Noisy QPSK Constellation")
plt.xlabel("In-phase")
plt.ylabel("Quadrature")
plt.grid()

plt.savefig("constellation.png")
print("Plot saved as constellation.png")
