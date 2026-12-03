import os
import argparse
import torch
import torch.backends.cudnn as cudnn

cudnn.benchmark = True

from mdistiller.models import cifar_model_dict, imagenet_model_dict, tiny_imagenet_model_dict
from mdistiller.distillers import distiller_dict
from mdistiller.dataset import get_dataset
from mdistiller.engine.utils import load_checkpoint, log_msg
from mdistiller.engine.cfg import CFG as cfg
from mdistiller.engine.cfg import show_cfg
from mdistiller.engine import trainer_dict

import random
import numpy as np

def seed_everything(seed: int=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_lt_teacher_path(cfg, seed, file_name):
    return os.path.join(
        cfg.DISTILLER.TEACHER + "_vanilla",
        "imb_fac_" + str(cfg.DATASET.TRAIN.IMB_FAC),
        "seed_" + str(seed),
        file_name,
    )


def main(cfg, args):
    seed = args.seed
    seed_everything(seed)

    experiment_name = cfg.EXPERIMENT.NAME
    if experiment_name == "":
        experiment_name = cfg.EXPERIMENT.TAG
    tags = cfg.EXPERIMENT.TAG.split(",")
    if args.opts:
        addtional_tags = ["{}:{}".format(k, v) for k, v in zip(args.opts[::2], args.opts[1::2])]
        tags += addtional_tags
        experiment_name += ",".join(addtional_tags)
    experiment_name = os.path.join(cfg.EXPERIMENT.PROJECT, experiment_name)
    experiment_name = os.path.join(experiment_name, 'seed_'+str(args.seed))

    if cfg.LOG.WANDB:
        try:
            import wandb

            wandb.init(project=cfg.EXPERIMENT.PROJECT, name=experiment_name, tags=tags)
        except:
            print(log_msg("Failed to use WANDB", "INFO"))
            cfg.LOG.WANDB = False

    show_cfg(cfg)
    train_loader, val_loader, num_data, num_classes = get_dataset(cfg)

    if cfg.DISTILLER.TYPE == "NONE":
        if cfg.DATASET.TYPE == "imagenet_lt":
            model_student = imagenet_model_dict[cfg.DISTILLER.STUDENT](pretrained=False)
        elif cfg.DATASET.TYPE == "tiny_imagenet_lt":
            model_student = tiny_imagenet_model_dict[cfg.DISTILLER.STUDENT][0](num_classes=num_classes)
        else:
            model_student = cifar_model_dict[cfg.DISTILLER.STUDENT][0](num_classes=num_classes)
        distiller = distiller_dict[cfg.DISTILLER.TYPE](model_student)
    else:
        print(log_msg("Loading teacher model", "INFO"))
        if cfg.DATASET.TYPE == "imagenet_lt":
            pretrain_model_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "../download_ckpts/imagenet_teachers",
                get_lt_teacher_path(cfg, seed, "pretrained.pth"),
            )
            print(log_msg("Teacher checkpoint: {}".format(pretrain_model_path), "INFO"))
            model_teacher = imagenet_model_dict[cfg.DISTILLER.TEACHER](pretrained=False)
            model_teacher.load_state_dict(load_checkpoint(pretrain_model_path)["model"])
            model_student = imagenet_model_dict[cfg.DISTILLER.STUDENT](pretrained=False)

        else:
            model_dict = tiny_imagenet_model_dict if cfg.DATASET.TYPE == "tiny_imagenet_lt" else cifar_model_dict
            net, pretrain_model_prefix = model_dict[cfg.DISTILLER.TEACHER]
            assert (
                pretrain_model_prefix is not None
            ), "no pretrain model for teacher {}".format(cfg.DISTILLER.TEACHER)
            pretrain_model_path = os.path.join(
                pretrain_model_prefix, get_lt_teacher_path(cfg, seed, "ckpt_epoch_240.pth")
            )
            print(log_msg("Teacher checkpoint: {}".format(pretrain_model_path), "INFO"))
            model_teacher = net(num_classes=num_classes)
            model_teacher.load_state_dict(load_checkpoint(pretrain_model_path)["model"])
            model_student = model_dict[cfg.DISTILLER.STUDENT][0](num_classes=num_classes)

        distiller = distiller_dict[cfg.DISTILLER.TYPE](
            model_student, model_teacher, cfg
        )
    distiller = torch.nn.DataParallel(distiller.cuda())

    if cfg.DISTILLER.TYPE != "NONE":
        print(
            log_msg(
                "Extra parameters of {}: {}\033[0m".format(
                    cfg.DISTILLER.TYPE, distiller.module.get_extra_parameters()
                ),
                "INFO",
            )
        )

    trainer = trainer_dict[cfg.SOLVER.TRAINER](
        experiment_name, distiller, train_loader, val_loader, cfg
    )
    trainer.train(resume=args.resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("training for knowledge distillation.")
    parser.add_argument("--cfg", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    parser.add_argument('--seed', default=42, type=int)

    args = parser.parse_args()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    main(cfg, args)
