from .cifar100_lt import get_cifar100_lt_dataloaders, get_cifar100_lt_val_loader
from .imagenet_lt import get_imagenet_lt_dataloaders, get_imagenet_lt_val_loader
from .tiny_imagenet_lt import get_tinyimagenet_lt_dataloader, get_tinyimagenet_lt_val_loader

def get_dataset(cfg):
    if cfg.DATASET.TYPE == "cifar100_lt":
        train_loader, val_loader, num_data = get_cifar100_lt_dataloaders(
            batch_size=cfg.SOLVER.BATCH_SIZE,
            val_batch_size=cfg.DATASET.TEST.BATCH_SIZE,
            num_workers=cfg.DATASET.NUM_WORKERS,
            imb_factor=cfg.DATASET.TRAIN.IMB_FAC,
        )
        num_classes = 100

    elif cfg.DATASET.TYPE == "imagenet_lt":
        train_loader, val_loader, num_data = get_imagenet_lt_dataloaders(
            batch_size=cfg.SOLVER.BATCH_SIZE,
            val_batch_size=cfg.DATASET.TEST.BATCH_SIZE,
            num_workers=cfg.DATASET.NUM_WORKERS,
            imb_factor=cfg.DATASET.TRAIN.IMB_FAC,
        )
        num_classes = 1000

    elif cfg.DATASET.TYPE == "tiny_imagenet_lt":
        train_loader, val_loader, num_data = get_tinyimagenet_lt_dataloader(
            batch_size=cfg.SOLVER.BATCH_SIZE,
            val_batch_size=cfg.DATASET.TEST.BATCH_SIZE,
            num_workers=cfg.DATASET.NUM_WORKERS,
            imb_factor=cfg.DATASET.TRAIN.IMB_FAC,
        )
        num_classes = 200

    else:
        raise NotImplementedError(cfg.DATASET.TYPE)

    return train_loader, val_loader, num_data, num_classes


def get_val_loader(dataset, val_batch_size):
    if dataset == "cifar100_lt":
        return get_cifar100_lt_val_loader(val_batch_size), 100
    elif dataset == "tiny_imagenet_lt":
        return get_tinyimagenet_lt_val_loader(val_batch_size), 200
    elif dataset == "imagenet_lt":
        return get_imagenet_lt_val_loader(val_batch_size), 1000
    raise NotImplementedError(dataset)
