import argparse
import gzip
import os
from struct import unpack

import matplotlib.pyplot as plt
import numpy as np

import mynn as nn


def load_mnist(images_path, labels_path):
    with gzip.open(images_path, 'rb') as f:
        _, num, rows, cols = unpack('>4I', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)
    with gzip.open(labels_path, 'rb') as f:
        _, num = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images.astype(np.float32) / 255.0, labels


def confusion_matrix(pred, target, num_classes=10):
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(pred, target):
        mat[t, p] += 1
    return mat


def build_model(model_name):
    if model_name == 'mlp':
        return nn.models.Model_MLP()
    if model_name == 'cnn':
        return nn.models.Model_CNN()
    raise ValueError(f'Unknown model type: {model_name}')


def main():
    parser = argparse.ArgumentParser(description='Evaluate saved model on MNIST test set.')
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--model-path', dest='model_path', type=str, required=True)
    parser.add_argument('--save-confusion', dest='save_confusion', action='store_true')
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_images_path = os.path.join(base_dir, 'dataset', 'MNIST', 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(base_dir, 'dataset', 'MNIST', 't10k-labels-idx1-ubyte.gz')

    test_imgs, test_labs = load_mnist(test_images_path, test_labels_path)
    model = build_model(args.model)
    model.load_model(args.model_path)

    logits = model(test_imgs)
    acc = nn.metric.accuracy(logits, test_labs)
    pred = np.argmax(logits, axis=-1)
    print(f'test accuracy: {acc:.6f}')

    if args.save_confusion:
        mat = confusion_matrix(pred, test_labs, num_classes=10)
        out_dir = os.path.join(base_dir, 'analysis_outputs')
        os.makedirs(out_dir, exist_ok=True)
        plt.figure(figsize=(6, 5))
        plt.imshow(mat, cmap='Blues')
        plt.colorbar()
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        out_path = os.path.join(out_dir, 'confusion_matrix.png')
        plt.savefig(out_path, dpi=180)
        plt.close()
        print(f'confusion matrix saved to: {out_path}')


if __name__ == '__main__':
    main()