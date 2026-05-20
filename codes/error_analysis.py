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
        _, _ = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images.astype(np.float32) / 255.0, labels


def build_model(model_name):
    if model_name == 'mlp':
        return nn.models.Model_MLP()
    if model_name == 'cnn':
        return nn.models.Model_CNN()
    raise ValueError(f'Unknown model type: {model_name}')


def confusion_matrix(pred, target, num_classes=10):
    mat = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, t in zip(pred, target):
        mat[t, p] += 1
    return mat


def save_misclassified(images, labels, pred, out_path, max_show=25):
    wrong_idx = np.where(pred != labels)[0][:max_show]
    if wrong_idx.shape[0] == 0:
        return

    cols = 5
    rows = int(np.ceil(wrong_idx.shape[0] / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.0 * rows))
    axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes):
        if i >= wrong_idx.shape[0]:
            ax.axis('off')
            continue
        idx = wrong_idx[i]
        ax.imshow(images[idx].reshape(28, 28), cmap='gray')
        ax.set_title(f't:{labels[idx]} p:{pred[idx]}')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_weight_visualization(model, out_dir):
    if isinstance(model, nn.models.Model_MLP):
        first_linear = None
        for layer in model.layers:
            if isinstance(layer, nn.op.Linear):
                first_linear = layer
                break
        if first_linear is None:
            return
        W = first_linear.params['W']  # [784, hidden]
        show_num = min(W.shape[1], 64)
        cols = 8
        rows = int(np.ceil(show_num / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.0 * rows))
        axes = np.array(axes).reshape(-1)
        for i, ax in enumerate(axes):
            if i >= show_num:
                ax.axis('off')
                continue
            ax.imshow(W[:, i].reshape(28, 28), cmap='RdBu')
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'mlp_first_layer_weights.png'), dpi=180)
        plt.close(fig)

    if isinstance(model, nn.models.Model_CNN):
        first_conv = None
        for layer in model.layers:
            if isinstance(layer, nn.op.conv2D):
                first_conv = layer
                break
        if first_conv is None:
            return
        W = first_conv.params['W']  # [out, in, k, k]
        show_num = W.shape[0]
        cols = min(show_num, 8)
        rows = int(np.ceil(show_num / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.0 * rows))
        axes = np.array(axes).reshape(-1)
        for i, ax in enumerate(axes):
            if i >= show_num:
                ax.axis('off')
                continue
            ax.imshow(W[i, 0], cmap='RdBu')
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'cnn_first_layer_kernels.png'), dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Error analysis and visualization.')
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--model-path', dest='model_path', type=str, required=True)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_images_path = os.path.join(base_dir, 'dataset', 'MNIST', 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(base_dir, 'dataset', 'MNIST', 't10k-labels-idx1-ubyte.gz')
    images, labels = load_mnist(test_images_path, test_labels_path)

    model = build_model(args.model)
    model.load_model(args.model_path)
    logits = model(images)
    pred = np.argmax(logits, axis=-1)
    acc = nn.metric.accuracy(logits, labels)
    print(f'test accuracy: {acc:.6f}')

    out_dir = os.path.join(base_dir, 'analysis_outputs')
    os.makedirs(out_dir, exist_ok=True)

    mat = confusion_matrix(pred, labels, num_classes=10)
    plt.figure(figsize=(6, 5))
    plt.imshow(mat, cmap='Blues')
    plt.colorbar()
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'confusion_matrix_{args.model}.png'), dpi=180)
    plt.close()

    save_misclassified(images, labels, pred, os.path.join(out_dir, f'misclassified_{args.model}.png'))
    save_weight_visualization(model, out_dir)
    print(f'analysis outputs saved to: {out_dir}')


if __name__ == '__main__':
    main()
