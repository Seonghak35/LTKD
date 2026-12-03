import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR100
from PIL import Image

def get_data_folder():
    data_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../data")
    if not os.path.isdir(data_folder):
        os.makedirs(data_folder)
    return data_folder

class CIFAR100_LT(Dataset):
    def __init__(self, root, download=False, train=True, transform=None, imb_factor=0.01):
        self.transform = transform
        self.train = train
        self.imb_factor = imb_factor
        self.num_classes = 100

        base_dataset = CIFAR100(root=root, train=train, download=download)
        self.data = base_dataset.data
        self.targets = np.array(base_dataset.targets)

        if train:
            self.gen_imbalanced_data()

    def gen_imbalanced_data(self):
        img_num_per_cls = self.get_img_num_per_cls(self.num_classes, self.imb_factor)
        new_data, new_targets = [], []
        targets_np = np.array(self.targets, dtype=np.int64)
        classes = np.arange(self.num_classes)

        for cls_idx, img_num in zip(classes, img_num_per_cls):
            idx = np.where(targets_np == cls_idx)[0]
            np.random.shuffle(idx)
            selec_idx = idx[:img_num]
            new_data.append(self.data[selec_idx])
            new_targets.extend([cls_idx] * img_num)

        self.data = np.vstack(new_data)
        self.targets = np.array(new_targets)

    def get_img_num_per_cls(self, num_classes, imb_factor):
        img_max = len(self.data) / num_classes
        img_num_per_cls = []
        for cls_idx in range(num_classes):
            num = img_max * (imb_factor ** (cls_idx / (num_classes - 1.0)))
            img_num_per_cls.append(int(num))
        return img_num_per_cls

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.train:
            return img, target, index
        else:
            return img, target

def get_cifar100_lt_train_transform():
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ]
    )

    return train_transform


def get_cifar100_lt_test_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ]
    )


def get_cifar100_lt_dataloaders(batch_size, val_batch_size, num_workers, imb_factor):
    data_folder = get_data_folder()
    train_transform = get_cifar100_lt_train_transform()
    train_set = CIFAR100_LT(
        root=data_folder, download=True, train=True, transform=train_transform, imb_factor=imb_factor
    )
    num_data = len(train_set)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = get_cifar100_lt_val_loader(val_batch_size)
    return train_loader, test_loader, num_data


def get_cifar100_lt_val_loader(val_batch_size):
    test_set = CIFAR100_LT(
        root=get_data_folder(), download=True, train=False,
        transform=get_cifar100_lt_test_transform(),
    )
    test_loader = DataLoader(
        test_set, batch_size=val_batch_size, shuffle=False, num_workers=1
    )
    return test_loader
