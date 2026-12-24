# Handwritten Digit Recognition with MindSpore and LeNet-5

A complete MNIST training and inference workflow implemented in a Jupyter notebook with MindSpore on Huawei Ascend. The project covers dataset loading, preprocessing, LeNet-5 construction, training, evaluation, checkpoint reload, and prediction visualization.

## Results

| Epoch | Train loss | Test loss | Test accuracy |
| ---: | ---: | ---: | ---: |
| 1 | 0.369606 | 0.049719 | 98.508% |
| 2 | 0.059757 | 0.042103 | 98.708% |
| 3 | 0.044173 | 0.039214 | **98.798%** |

![Prediction samples](results/prediction_result.png)

## Implementation

- Loads the IDX-format MNIST training and test files with `MnistDataset`.
- Resizes images to `32 x 32`, rescales and normalizes pixel values, casts labels, and builds batches of size 32.
- Implements `LeNet5` with two convolutional blocks, ReLU activations, max pooling, and three dense layers.
- Uses `SoftmaxCrossEntropyWithLogits` and `Momentum` with learning rate `0.01` and momentum `0.9`.
- Trains for three epochs with a custom `value_and_grad` training loop and evaluates loss and accuracy after each epoch.
- Saves and reloads model parameters, then predicts a test batch and visualizes eight samples.

## Recorded Environment

- Python `3.10`
- MindSpore `2.4.10`
- Ascend environment with CANN `8.0.0`
- NumPy and Matplotlib
- The original experiment ran in Huawei Cloud ModelArts using JupyterLab `4.4.10`

The notebook uses `GRAPH_MODE` and `device_target="Ascend"`. To run on CPU for a local smoke test, change the device target to `"CPU"` before executing the training cells.

## Dataset Layout

The raw MNIST files are not committed. Create the following layout in the repository root, or update the paths in the notebook:

```text
MNIST_Data/
├── train/
│   ├── train-images-idx3-ubyte
│   └── train-labels-idx1-ubyte
└── test/
    ├── t10k-images-idx3-ubyte
    └── t10k-labels-idx1-ubyte
```

Run the notebook from the repository root so its relative paths resolve correctly:

```powershell
jupyter lab lenet_mnist.ipynb
```

The notebook writes `save_direct.ckpt`, `training_history.json`, and `prediction_result.png` to its working directory.

## Included Artifacts

```text
lenet_mnist.ipynb                 source notebook with the full workflow
results/training_history.json     recorded per-epoch metrics
results/prediction_result.png     eight sample predictions
results/lenet_mnist.ckpt          saved model parameters
```

## Limitations

- MNIST is a clean benchmark dataset; high accuracy does not imply robustness on real-world handwritten forms.
- This project demonstrates framework fundamentals and a complete training loop rather than novel model architecture research.
