import argparse
import gzip
import json
import os
from struct import unpack

import matplotlib.pyplot as plt
import numpy as np

import mynn as nn
from draw_tools.plot import plot


def load_mnist(images_path, labels_path):
    with gzip.open(images_path, 'rb') as f:
        _, num, rows, cols = unpack('>4I', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows * cols)

    with gzip.open(labels_path, 'rb') as f:
        _, num = unpack('>2I', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images, labels


def split_train_valid(images, labels, valid_size=10000, seed=309):
    np.random.seed(seed)
    idx = np.random.permutation(np.arange(images.shape[0]))
    images = images[idx]
    labels = labels[idx]

    valid_imgs = images[:valid_size]
    valid_labs = labels[:valid_size]
    train_imgs = images[valid_size:]
    train_labs = labels[valid_size:]
    return train_imgs, train_labs, valid_imgs, valid_labs


def build_model(model_name, input_dim, num_classes):
    if model_name == 'mlp':
        return nn.models.Model_MLP([input_dim, 600, num_classes], 'ReLU', [1e-4, 1e-4])
    if model_name == 'cnn':
        return nn.models.Model_CNN()
    raise ValueError(f'Unknown model: {model_name}')


def build_optimizer(opt_name, lr, model, momentum):
    if opt_name == 'sgd':
        return nn.optimizer.SGD(init_lr=lr, model=model)
    if opt_name == 'momentum':
        return nn.optimizer.MomentGD(init_lr=lr, model=model, mu=momentum)
    raise ValueError(f'Unknown optimizer: {opt_name}')


def build_scheduler(scheduler_name, optimizer):
    if scheduler_name == 'none':
        return None
    if scheduler_name == 'multistep':
        return nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[800, 2400, 4000], gamma=0.5)
    if scheduler_name == 'exp':
        return nn.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.9995)
    raise ValueError(f'Unknown scheduler: {scheduler_name}')


def run_single_experiment(args):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    train_images_path = os.path.join(base_dir, 'dataset', 'MNIST', 'train-images-idx3-ubyte.gz')
    train_labels_path = os.path.join(base_dir, 'dataset', 'MNIST', 'train-labels-idx1-ubyte.gz')

    images, labels = load_mnist(train_images_path, train_labels_path)
    train_imgs, train_labs, valid_imgs, valid_labs = split_train_valid(images, labels, valid_size=args.valid_size, seed=args.seed)
    if args.max_train_samples is not None:
        train_imgs = train_imgs[:args.max_train_samples]
        train_labs = train_labs[:args.max_train_samples]
    if args.max_valid_samples is not None:
        valid_imgs = valid_imgs[:args.max_valid_samples]
        valid_labs = valid_labs[:args.max_valid_samples]

    train_imgs = train_imgs.astype(np.float32) / 255.0
    valid_imgs = valid_imgs.astype(np.float32) / 255.0

    model = build_model(args.model, input_dim=train_imgs.shape[-1], num_classes=int(train_labs.max() + 1))
    optimizer = build_optimizer(args.optimizer, args.lr, model, args.momentum)
    scheduler = build_scheduler(args.scheduler, optimizer)
    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=int(train_labs.max() + 1))

    runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn, batch_size=args.batch_size, scheduler=scheduler)

    tag = f"{args.model}_{args.optimizer}_{args.scheduler}"
    save_dir = os.path.join(base_dir, 'best_models', tag)
    os.makedirs(save_dir, exist_ok=True)

    runner.train(
        [train_imgs, train_labs],
        [valid_imgs, valid_labs],
        num_epochs=args.epochs,
        log_iters=args.log_iters,
        eval_iters=max(1, args.eval_iters),
        save_dir=save_dir
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.set_tight_layout(True)
    plot(runner, axes.reshape(-1))
    curve_path = os.path.join(save_dir, 'learning_curve.png')
    plt.savefig(curve_path, dpi=180)
    plt.close(fig)

    result = {
        'tag': tag,
        'best_dev_score': runner.best_score,
        'final_train_loss': float(runner.train_loss[-1]) if len(runner.train_loss) > 0 else None,
        'final_dev_loss': float(runner.dev_loss[-1]) if len(runner.dev_loss) > 0 else None,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'optimizer': args.optimizer,
        'scheduler': args.scheduler,
        'model': args.model
    }
    with open(os.path.join(save_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description='Train MLP/CNN on MNIST for Project-1.')
    parser.add_argument('--model', type=str, default='mlp', choices=['mlp', 'cnn'])
    parser.add_argument('--optimizer', type=str, default='sgd', choices=['sgd', 'momentum'])
    parser.add_argument('--scheduler', type=str, default='multistep', choices=['none', 'multistep', 'exp'])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.06)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--valid-size', dest='valid_size', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=309)
    parser.add_argument('--log-iters', dest='log_iters', type=int, default=100)
    parser.add_argument('--eval-iters', dest='eval_iters', type=int, default=1)
    parser.add_argument('--max-train-samples', dest='max_train_samples', type=int, default=None)
    parser.add_argument('--max-valid-samples', dest='max_valid_samples', type=int, default=None)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_single_experiment(args)