import os
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets
from torchvision import transforms
from torchvision.datasets import ImageFolder
import numpy as np
from PIL import Image


data_folder = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../data/tiny-imagenet-200"
)


class TinyImageNet_LT(Dataset):
    def __init__(self, root, train=True, transform=None, imb_factor=0.01):
        self.transform = transform
        self.train = train
        self.imb_factor = imb_factor
        self.root = os.path.join(root, 'train' if train else 'val')

        self.base_dataset = ImageFolder(self.root)
        self.samples = self.base_dataset.samples
        self.targets = np.array([s[1] for s in self.samples])
        self.num_classes = len(self.base_dataset.classes)

        if self.train:
            self.gen_imbalanced_data()

    def gen_imbalanced_data(self):
        img_num_per_cls = self.get_img_num_per_cls(self.num_classes, self.imb_factor)
        new_samples = []
        targets_np = np.array(self.targets, dtype=np.int64)

        for cls_idx, img_num in enumerate(img_num_per_cls):
            idx = np.where(targets_np == cls_idx)[0]
            np.random.shuffle(idx)
            selec_idx = idx[:img_num]
            new_samples.extend([self.samples[i] for i in selec_idx])
        
        self.samples = new_samples
        self.targets = [s[1] for s in self.samples]

    def get_img_num_per_cls(self, num_classes, imb_factor):
        img_max = len(self.samples) / num_classes
        img_num_per_cls = []
        for cls_idx in range(num_classes):
            num = img_max * (imb_factor ** (cls_idx / (num_classes - 1.0)))
            img_num_per_cls.append(int(num))
        return img_num_per_cls

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        img = Image.open(path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        if self.train:
            return img, target, index
        else:
            return img, target

def get_tinyimagenet_lt_train_transform():
    train_transform = transforms.Compose(
        [
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262]),
        ]
    )
    return train_transform

def get_tinyimagenet_lt_test_transform():
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2302, 0.2265, 0.2262]),
        ]
    )
    return test_transform


def get_tinyimagenet_lt_dataloader(batch_size, val_batch_size, num_workers, imb_factor):
    """Data Loader for tiny-imagenet"""
    train_transform = get_tinyimagenet_lt_train_transform()
    train_set = TinyImageNet_LT(data_folder, train=True, transform=train_transform, imb_factor=imb_factor)
    num_data = len(train_set)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = get_tinyimagenet_lt_val_loader(val_batch_size)
    return train_loader, test_loader, num_data


def get_tinyimagenet_lt_val_loader(val_batch_size):
    train_folder = os.path.join(data_folder, "train")
    test_folder = os.path.join(data_folder, "val")
    class_to_idx = datasets.ImageFolder(train_folder).class_to_idx

    test_set = datasets.ImageFolder(test_folder, transform=get_tinyimagenet_lt_test_transform())
    test_set.class_to_idx = class_to_idx
    test_set.samples = [
        (path, class_to_idx[os.path.basename(os.path.dirname(path))]) for path, _ in test_set.samples
    ]
    test_loader = DataLoader(
        test_set, batch_size=val_batch_size, shuffle=False, num_workers=1
    )
    return test_loader
