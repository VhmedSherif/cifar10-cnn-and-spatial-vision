# CIFAR-10 Deep CNN vs. Dense ANN Benchmark & From-Scratch Spatial Vision

Two complementary Computer Vision engineering notebooks covering low-level **2D spatial convolution from scratch in NumPy** and a rigorous **Fully Connected ANN vs. Convolutional Neural Network (CNN)** benchmark on Kaggle **CIFAR-10**.

## 1. Kaggle CIFAR-10 Holdout Benchmark (`notebooks/01_CIFAR10_ANN_vs_CNN_Benchmark.ipynb`)

| Architecture | Trainable Parameters | Test Accuracy | Misclassification Reduction | Key takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Fully Connected ANN (MLP)** | `3,810,826` | `48.66%` | Baseline | Flattening `32x32x3` destroys 2D spatial locality |
| **3-Block ConvNet (BatchNorm + Dropout)** | **`816,234`** (`4.67x` smaller) | **`85.08%`** (`+36.42 pp`) | **`-70.9%` errors** | Solves `1,983 / 5,000` test images missed by the ANN |

## 2. Spatial Filtering & Edge Detection From Scratch (`notebooks/02_Spatial_Filtering_and_Sobel_From_Scratch.ipynb`)

- **2D Gaussian Smoothing**: Analytical 2D Gaussian kernel synthesis and zero-padded 2D spatial convolution built purely in NumPy without OpenCV filter shortcuts.
- **Order-Statistics Denoising**: Non-linear **Median**, **Min**, and **Max** sliding-window filters benchmarking impulse (salt-and-pepper) noise removal.
- **Sobel Gradient Edge Detector**: Horizontal ($G_x$), vertical ($G_y$), and gradient magnitude ($\sqrt{G_x^2 + G_y^2}$) edge maps on geometric chessboard patterns.

## Quick Start

```bash
pip install -r requirements.txt
```
Run either notebook directly in **VS Code** or **Google Colab**.
