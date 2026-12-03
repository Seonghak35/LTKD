import os
import torch
import torch.nn as nn
import numpy as np
import sys
import time
from tqdm import tqdm
from collections import defaultdict

def compute_group_accuracy(y_true, y_pred, group_classes):
    correct = defaultdict(int)
    total = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        total[t] += 1
        if t == p:
            correct[t] += 1
    acc = [correct[c] / total[c] for c in group_classes if total[c] > 0]
    return 100 * np.mean(acc) if acc else 0.0

def get_group_split(dataset):
    boundaries = {
        "cifar100_lt": (33, 67, 100),
        "tiny_imagenet_lt": (67, 134, 200),
        "imagenet_lt": (333, 667, 1000),
    }
    if dataset not in boundaries:
        return None
    b1, b2, b3 = boundaries[dataset]
    return list(range(0, b1)), list(range(b1, b2)), list(range(b2, b3))


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def validate(val_loader, distiller, group_split=None):
    batch_time, losses, top1, top5 = [AverageMeter() for _ in range(4)]
    criterion = nn.CrossEntropyLoss()
    num_iter = len(val_loader)
    pbar = tqdm(range(num_iter))

    distiller.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        start_time = time.time()
        for idx, (image, target) in enumerate(val_loader):
            image = image.float().cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            output = distiller(image=image)

            loss = criterion(output, target)
            acc1, acc5 = accuracy(output, target, topk=(1, 5))

            batch_size = image.size(0)
            losses.update(loss.cpu().detach().numpy().mean(), batch_size)
            top1.update(acc1[0], batch_size)
            top5.update(acc5[0], batch_size)

            all_preds.extend(output.argmax(1).cpu().numpy())
            all_targets.extend(target.cpu().numpy())

            batch_time.update(time.time() - start_time)
            start_time = time.time()
            msg = "Top-1:{top1.avg:.3f}| Top-5:{top5.avg:.3f}".format(
                top1=top1, top5=top5
            )
            pbar.set_description(log_msg(msg, "EVAL"))
            pbar.update()

        if group_split is not None:
            acc_head = compute_group_accuracy(all_targets, all_preds, group_split[0])
            acc_med = compute_group_accuracy(all_targets, all_preds, group_split[1])
            acc_tail = compute_group_accuracy(all_targets, all_preds, group_split[2])
        else:
            acc_head = acc_med = acc_tail = -1

    pbar.close()

    return top1.avg, top5.avg, losses.avg, acc_head, acc_med, acc_tail


def log_msg(msg, mode="INFO"):
    color_map = {
        "INFO": 36,
        "TRAIN": 32,
        "EVAL": 31,
    }
    msg = "\033[{}m[{}] {}\033[0m".format(color_map[mode], mode, msg)
    return msg


def adjust_learning_rate(epoch, cfg, optimizer):
    steps = np.sum(epoch > np.asarray(cfg.SOLVER.LR_DECAY_STAGES))
    if steps > 0:
        new_lr = cfg.SOLVER.LR * (cfg.SOLVER.LR_DECAY_RATE**steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = new_lr
        return new_lr
    return cfg.SOLVER.LR


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def save_checkpoint(obj, path):
    with open(path, "wb") as f:
        torch.save(obj, f)


def load_checkpoint(path):
    with open(path, "rb") as f:
        return torch.load(f, map_location="cpu")
