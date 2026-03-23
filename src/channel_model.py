import numpy as np

def add_awgn(signal, snr_db=10):
    signal_power = np.mean(abs(signal)**2)
    snr_linear = 10**(snr_db/10)
    noise_power = signal_power/snr_linear

    noise = np.sqrt(noise_power/2) * (
        np.random.randn(len(signal)) +
        1j*np.random.randn(len(signal))
    )

    return signal + noise
