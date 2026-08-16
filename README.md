# custom-autograd-engine

A small, from-scratch autograd engine (inspired by [Karpathy's micrograd](https://github.com/karpathy/micrograd)), built to understand how backpropagation and neural network training actually work under the hood — no PyTorch required for the core engine.

## How it works

Every number is wrapped in a `Value` object that tracks:
- its data (the actual number)
- its gradient (how much the final output changes with respect to it)
- the operation and parent nodes that created it

When you call `.backward()` on a final `Value` (e.g. a loss), it topologically sorts the computation graph and applies the chain rule node by node, accumulating gradients back through every operation that touched it.

On top of that, `nn.py` builds a tiny neural network library:
- `Neuron` — weighted sum of inputs + bias, optionally passed through ReLU
- `Layer` — a group of neurons
- `MLP` — multiple layers chained together (a multi-layer perceptron)

## Files

| File | Description |
|---|---|
| [engine.py](engine.py) | The core `Value` class: scalar autograd engine (`+`, `*`, `**`, `relu`, `backward`) |
| [nn.py](nn.py) | `Neuron`, `Layer`, and `MLP` built on top of `Value` |
| [train.py](train.py) | Minimal example: trains a small MLP on a toy binary classification dataset using the scalar engine |
| [makemore_mlp.py](makemore_mlp.py) | A character-level name generator (adapted from Karpathy's [makemore](https://github.com/karpathy/makemore)) built with real `torch.Tensor` + `torch.autograd`, included as a "next step" reference for what the same ideas look like at scale |

## Usage

### Scalar engine demo
```bash
python train.py
```
Trains a 3-input, two-hidden-layer MLP on 4 toy examples and prints the loss dropping each step.

### Tensor-based name generator
```bash
pip install -r requirements-makemore.txt
python makemore_mlp.py
```
Downloads a dataset of ~32K names, trains a character-level MLP with PyTorch, and generates new name-like strings. Loss curve and character embedding plots are saved to `makemore_out/`.

## Why both a scalar engine and a PyTorch script?

`engine.py`/`nn.py`/`train.py` show *how* backprop works — one number, one operation at a time. `makemore_mlp.py` shows the same mental model at production scale, where every `Value` becomes a whole tensor of numbers computed in parallel (and optionally on a GPU). See the docstring at the top of [makemore_mlp.py](makemore_mlp.py) for the direct mapping between the two.
