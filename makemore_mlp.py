# -*- coding: utf-8 -*-
"""
makemore_mlp.py

A character-level name generator, adapted from Andrej Karpathy's makemore
MLP lecture (https://github.com/karpathy/makemore).

HOW THIS RELATES TO engine.py / nn.py
--------------------------------------
The rest of this repo (engine.py, nn.py, train.py) is a hand-rolled,
scalar-by-scalar autograd engine: every number is a `Value` object, and
gradients are tracked one multiply/add at a time through a Python graph.
That's great for understanding *how* backprop works, but it does not scale:
this script trains a network with ~11,000 parameters over 200,000 steps,
which would take a scalar engine an impractically long time (every single
weight, embedding lookup, and matrix multiply would be its own chain of
Python-object math).

So this script intentionally swaps in `torch.Tensor` + `torch.autograd`,
which is the "industrial strength" version of the exact same idea:
- `Value.data` / `Value.grad`      -> `Tensor.data` / `Tensor.grad`
- `Value._backward()` per op       -> `loss.backward()` walks the whole
                                       tensor graph in one call
- manual `for p in parameters: ...`-> the same loop, just over tensors
It's included here as a "next step" reference: once you understand why
`Value.backward()` works, this is what the same mental model looks like
once every `Value` becomes a whole tensor of numbers computed in parallel.

WHAT THE MODEL DOES
--------------------
Given the last few characters of a name, predict the next character.
Repeat one character at a time until a special "end" token is produced.
Trained on ~32K names, it starts generating plausible-looking fake names.

Run:
    pip install -r requirements-makemore.txt
    python makemore_mlp.py
"""

import os
import random
import urllib.request

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of popping up a window
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_PATH = "names.txt"
OUTPUT_DIR = "makemore_out"

BLOCK_SIZE = 3      # how many previous characters we look at to predict the next one
N_EMBD = 10         # size of each character's embedding vector
N_HIDDEN = 200       # size of the hidden layer
BATCH_SIZE = 32
N_STEPS = 200_000
SEED = 2147483647


def download_dataset(path=DATA_PATH, url=DATA_URL):
    """Fetch names.txt once and cache it locally (replaces the notebook's `!wget`)."""
    if not os.path.exists(path):
        print(f"Downloading {url} -> {path}")
        urllib.request.urlretrieve(url, path)
    return path


def build_vocab(words):
    """
    Map every character that appears in the dataset to an integer, plus a
    special '.' token (index 0) used to mark the start/end of a name.
    """
    chars = sorted(list(set("".join(words))))
    stoi = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def build_dataset(words, stoi, block_size=BLOCK_SIZE):
    """
    Turn a list of names into (X, Y) training pairs: X is a sliding window
    of `block_size` previous character indices, Y is the next character.
    e.g. "emma" -> ... -> X=[.,.,e] Y=m,  X=[.,e,m] Y=m,  X=[e,m,m] Y=a, ...
    """
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]  # slide the window forward
    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y


def init_model(vocab_size, block_size=BLOCK_SIZE, n_embd=N_EMBD, n_hidden=N_HIDDEN, seed=SEED):
    """
    Initialize the model parameters, same shapes as the original notebook:
      C  : (vocab_size, n_embd)         character embedding table
      W1 : (block_size * n_embd, n_hidden), b1 : (n_hidden,)   hidden layer
      W2 : (n_hidden, vocab_size),          b2 : (vocab_size,)  output layer
    """
    g = torch.Generator().manual_seed(seed)
    C = torch.randn((vocab_size, n_embd), generator=g)
    W1 = torch.randn((block_size * n_embd, n_hidden), generator=g)
    b1 = torch.randn(n_hidden, generator=g)
    W2 = torch.randn((n_hidden, vocab_size), generator=g)
    b2 = torch.randn(vocab_size, generator=g)
    parameters = [C, W1, b1, W2, b2]
    for p in parameters:
        p.requires_grad = True
    return parameters


def forward(parameters, X, block_size=BLOCK_SIZE):
    """Embed -> flatten -> hidden tanh layer -> output logits."""
    C, W1, b1, W2, b2 = parameters
    emb = C[X]                                        # (batch, block_size, n_embd)
    h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)  # (batch, n_hidden)
    logits = h @ W2 + b2                               # (batch, vocab_size)
    return logits


def train(parameters, Xtr, Ytr, n_steps=N_STEPS, batch_size=BATCH_SIZE, seed=SEED):
    """
    Minibatch gradient descent: same loop as train.py's "hiker walking
    downhill", just with tensors instead of scalar Values, and a learning
    rate that decays partway through training.
    """
    g = torch.Generator().manual_seed(seed)
    lossi = []
    for i in range(n_steps):
        ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)

        logits = forward(parameters, Xtr[ix])
        loss = F.cross_entropy(logits, Ytr[ix])

        for p in parameters:
            p.grad = None
        loss.backward()

        lr = 0.1 if i < 100_000 else 0.01
        for p in parameters:
            p.data += -lr * p.grad

        lossi.append(loss.log10().item())
        if i % 20_000 == 0:
            print(f"step {i:>7} / {n_steps} | loss {loss.item():.4f}")

    return lossi


@torch.no_grad()
def split_loss(parameters, X, Y, name):
    logits = forward(parameters, X)
    loss = F.cross_entropy(logits, Y)
    print(f"{name:>5} loss: {loss.item():.4f}")
    return loss.item()


@torch.no_grad()
def sample_names(parameters, itos, n=20, block_size=BLOCK_SIZE, seed=SEED + 10):
    """Generate new names by repeatedly sampling the predicted next character."""
    g = torch.Generator().manual_seed(seed)
    names = []
    for _ in range(n):
        out = []
        context = [0] * block_size
        while True:
            logits = forward(parameters, torch.tensor([context]), block_size)
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            out.append(ix)
            if ix == 0:
                break
        names.append("".join(itos[i] for i in out[:-1]))
    return names


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    download_dataset()

    words = open(DATA_PATH, "r").read().splitlines()
    stoi, itos = build_vocab(words)
    vocab_size = len(stoi)

    # 80/10/10 train/dev/test split, shuffled with a fixed seed for reproducibility
    random.seed(42)
    random.shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    Xtr, Ytr = build_dataset(words[:n1], stoi)
    Xdev, Ydev = build_dataset(words[n1:n2], stoi)
    Xte, Yte = build_dataset(words[n2:], stoi)

    parameters = init_model(vocab_size)
    print(f"parameters: {sum(p.nelement() for p in parameters)}")

    lossi = train(parameters, Xtr, Ytr)

    plt.figure()
    plt.plot(lossi)
    plt.xlabel("step")
    plt.ylabel("log10(loss)")
    plt.title("training loss")
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))

    split_loss(parameters, Xtr, Ytr, "train")
    split_loss(parameters, Xdev, Ydev, "dev")
    split_loss(parameters, Xte, Yte, "test")

    C = parameters[0]
    plt.figure(figsize=(8, 8))
    plt.scatter(C[:, 0].data, C[:, 1].data, s=200)
    for i in range(C.shape[0]):
        plt.text(C[i, 0].item(), C[i, 1].item(), itos[i], ha="center", va="center", color="white")
    plt.grid("minor")
    plt.title("character embeddings (dims 0 and 1)")
    plt.savefig(os.path.join(OUTPUT_DIR, "embeddings.png"))

    print("\nsampled names:")
    for name in sample_names(parameters, itos):
        print(name)

    print(f"\nplots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
