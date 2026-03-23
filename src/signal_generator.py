import numpy as np

def generate_bpsk(n=1000):
    bits = np.random.randint(0, 2, n)
    signal = 2*bits - 1
    return signal

def generate_qpsk(n=1000):
    bits = np.random.randint(0, 4, n)
    mapping = {
        0: 1+1j,
        1: -1+1j,
        2: -1-1j,
        3: 1-1j
    }
    signal = np.array([mapping[b] for b in bits])
    return signal

if __name__ == "__main__":
    sig = generate_qpsk()
    print(sig[:10])

