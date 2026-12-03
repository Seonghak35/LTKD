import argparse
import torch
import torch.backends.cudnn as cudnn

cudnn.benchmark = True

from mdistiller.distillers import Vanilla
from mdistiller.models import cifar_model_dict, imagenet_model_dict, tiny_imagenet_model_dict
from mdistiller.dataset import get_val_loader
from mdistiller.engine.utils import load_checkpoint, validate, get_group_split


if __name__ == "__main__":
    parser = argparse.ArgumentParser("evaluation on the (balanced) test set.")
    parser.add_argument("-m", "--model", type=str, default="")
    parser.add_argument("-c", "--ckpt", type=str, required=True)
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        default="cifar100_lt",
        choices=["cifar100_lt", "tiny_imagenet_lt", "imagenet_lt"],
    )
    parser.add_argument("-bs", "--batch-size", type=int, default=64)
    args = parser.parse_args()

    val_loader, num_classes = get_val_loader(args.dataset, args.batch_size)
    if args.dataset == "imagenet_lt":
        model = imagenet_model_dict[args.model](pretrained=False)
    elif args.dataset == "tiny_imagenet_lt":
        model = tiny_imagenet_model_dict[args.model][0](num_classes=num_classes)
    else:
        model = cifar_model_dict[args.model][0](num_classes=num_classes)
    model.load_state_dict(load_checkpoint(args.ckpt)["model"])

    model = Vanilla(model)
    model = model.cuda()
    model = torch.nn.DataParallel(model)
    test_acc, test_acc_top5, test_loss, acc_head, acc_med, acc_tail = validate(
        val_loader, model, group_split=get_group_split(args.dataset)
    )
    print(
        "Top-1: {:.2f} | Top-5: {:.2f} | Head: {:.2f} | Medium: {:.2f} | Tail: {:.2f}".format(
            float(test_acc), float(test_acc_top5), acc_head, acc_med, acc_tail
        )
    )
