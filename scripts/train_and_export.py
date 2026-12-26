"""Train a 784-128-10 MNIST network with NumPy and export it for NeuroX."""
import os
import struct
import urllib.request

import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DATA_PATH = "data/mnist.npz"
MODEL_PATH = "models/mnist_mlp.nrx"
REF_PATH = "models/reference.bin"

EPOCHS, BATCH, LR = 10, 128, 0.1
N_REF = 100  # number of test images saved as reference vectors

rng = np.random.default_rng(42)


def load_mnist():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print("Downloading MNIST...")
        urllib.request.urlretrieve(URL, DATA_PATH)
    d = np.load(DATA_PATH)
    prep = lambda x: (x.reshape(len(x), 784) / 255.0).astype(np.float32)
    return prep(d["x_train"]), d["y_train"], prep(d["x_test"]), d["y_test"]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # subtract max: numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(x, W1, b1, W2, b2):
    z1 = x @ W1 + b1
    a1 = np.maximum(0, z1)
    z2 = a1 @ W2 + b2
    return z1, a1, softmax(z2)


def main():
    x_tr, y_tr, x_te, y_te = load_mnist()

    # He initialization, float32 throughout (matches C++ float)
    W1 = (rng.standard_normal((784, 128), dtype=np.float32) * np.sqrt(2 / 784)).astype(np.float32)
    b1 = np.zeros(128, dtype=np.float32)
    W2 = (rng.standard_normal((128, 10), dtype=np.float32) * np.sqrt(2 / 128)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)

    n = len(x_tr)
    for epoch in range(EPOCHS):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = idx[s:s + BATCH]
            x, y = x_tr[b], y_tr[b]
            z1, a1, p = forward(x, W1, b1, W2, b2)

            # Backpropagation for softmax + cross-entropy
            dz2 = p.copy()
            dz2[np.arange(len(b)), y] -= 1
            dz2 /= len(b)
            dW2 = a1.T @ dz2
            db2 = dz2.sum(axis=0)
            dz1 = (dz2 @ W2.T) * (z1 > 0)
            dW1 = x.T @ dz1
            db1 = dz1.sum(axis=0)

            W1 -= LR * dW1; b1 -= LR * db1
            W2 -= LR * dW2; b2 -= LR * db2

        _, _, p_te = forward(x_te, W1, b1, W2, b2)
        acc = (p_te.argmax(axis=1) == y_te).mean()
        print(f"epoch {epoch + 1:2d}  test accuracy: {acc * 100:.2f}%")

    os.makedirs("models", exist_ok=True)
    f32 = lambda a: np.ascontiguousarray(a, dtype="<f4").tobytes()

    # ---- Export model in NRX1 format ----
    with open(MODEL_PATH, "wb") as f:
        f.write(struct.pack("<4sII", b"NRX1", 1, 4))
        f.write(struct.pack("<III", 0, 784, 128)); f.write(f32(W1)); f.write(f32(b1))
        f.write(struct.pack("<I", 1))                                   # ReLU
        f.write(struct.pack("<III", 0, 128, 10)); f.write(f32(W2)); f.write(f32(b2))
        f.write(struct.pack("<I", 2))                                   # Softmax

    # ---- Export reference vectors: inputs, expected probabilities, labels ----
    xr, yr = x_te[:N_REF], y_te[:N_REF]
    _, _, pr = forward(xr, W1, b1, W2, b2)
    with open(REF_PATH, "wb") as f:
        f.write(struct.pack("<III", N_REF, 784, 10))
        f.write(f32(xr)); f.write(f32(pr))
        f.write(yr.astype("<u4").tobytes())

    print(f"Wrote {MODEL_PATH} ({os.path.getsize(MODEL_PATH)} bytes)")
    print(f"Wrote {REF_PATH} ({os.path.getsize(REF_PATH)} bytes)")


if __name__ == "__main__":
    main()