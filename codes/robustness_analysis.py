import argparse
import gzip
import os
from struct import unpack

import numpy as np

import mynn as nn


def load_mnist(images_path, labels_path):
    with gzip.open(images_path, 'rb') as f:
        _, num, rows, cols = unpack('>4I', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
    with gzip.open(labels_path, 'rb') as f:
        _, _ = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images.astype(np.float32) / 255.0, labels


def add_gaussian_noise(images, sigma=0.1):
    noisy = images + np.random.normal(loc=0.0, scale=sigma, size=images.shape)
    return np.clip(noisy, 0.0, 1.0)


def shift_images(images, shift_h=1, shift_w=1):
    n = images.shape[0]
    imgs = images.reshape(n, 28, 28)
    shifted = np.zeros_like(imgs)

    src_h_start = max(0, -shift_h)
    src_h_end = min(28, 28 - shift_h) if shift_h >= 0 else 28
    src_w_start = max(0, -shift_w)
    src_w_end = min(28, 28 - shift_w) if shift_w >= 0 else 28

    dst_h_start = max(0, shift_h)
    dst_h_end = dst_h_start + (src_h_end - src_h_start)
    dst_w_start = max(0, shift_w)
    dst_w_end = dst_w_start + (src_w_end - src_w_start)

    shifted[:, dst_h_start:dst_h_end, dst_w_start:dst_w_end] = imgs[:, src_h_start:src_h_end, src_w_start:src_w_end]
    return shifted.reshape(n, -1)


def build_model(model_name):
    if model_name == 'mlp':
        return nn.models.Model_MLP()
    if model_name == 'cnn':
        return nn.models.Model_CNN()
    raise ValueError(f'Unknown model type: {model_name}')


def evaluate(model, images, labels):
    logits = model(images)
    return nn.metric.accuracy(logits, labels)


def main():
    parser = argparse.ArgumentParser(description='Robustness analysis under perturbations.')
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--model-path', dest='model_path', type=str, required=True)
    parser.add_argument('--noise-sigma', dest='noise_sigma', type=float, default=0.15)
    parser.add_argument('--shift-h', dest='shift_h', type=int, default=2)
    parser.add_argument('--shift-w', dest='shift_w', type=int, default=2)
    parser.add_argument('--seed', type=int, default=309)
    args = parser.parse_args()

    np.random.seed(args.seed)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_images_path = os.path.join(base_dir, 'dataset', 'MNIST', 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(base_dir, 'dataset', 'MNIST', 't10k-labels-idx1-ubyte.gz')
    images, labels = load_mnist(test_images_path, test_labels_path)

    model = build_model(args.model)
    model.load_model(args.model_path)

    clean_acc = evaluate(model, images, labels)
    noisy_acc = evaluate(model, add_gaussian_noise(images, sigma=args.noise_sigma), labels)
    shifted_acc = evaluate(model, shift_images(images, args.shift_h, args.shift_w), labels)

    print(f'clean accuracy:   {clean_acc:.6f}')
    print(f'noise accuracy:   {noisy_acc:.6f} (sigma={args.noise_sigma})')
    print(f'shift accuracy:   {shifted_acc:.6f} (shift_h={args.shift_h}, shift_w={args.shift_w})')


if __name__ == '__main__':
    main()
