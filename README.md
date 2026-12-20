# GTSRB: neural networks from scratch

Assignment: NumPy neural-network library (B1, B2), PyTorch cross-check (B3), ReLU geometry (B4).

## Layout
- `nn/layers.py`: `Param`, `FullyConnected`, `ReLU`, `Dropout`, `BatchNorm1d`, `Sequential`
- `nn/loss.py`: stable softmax cross-entropy, L2 regularisation
- `nn/optim.py`: SGD with momentum, Adam, cosine learning-rate schedule
- `tests/`: gradient checks (run each file with `python tests/<file>.py`)

## Run the checks
```
python tests/test_layers.py
python tests/test_model.py
python tests/test_optim.py
```
