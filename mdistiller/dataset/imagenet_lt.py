import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from PIL import Image


data_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../data/imagenet')


class ImageNet_LT(Dataset):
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


def get_imagenet_lt_train_transform(mean, std):
    normalize = transforms.Normalize(mean=mean, std=std)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform

def get_imagenet_lt_test_transform(mean, std):
    normalize = transforms.Normalize(mean=mean, std=std)
    test_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return test_transform


def get_imagenet_lt_dataloaders(batch_size, val_batch_size, num_workers, imb_factor,
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):

    train_transform = get_imagenet_lt_train_transform(mean, std)
    train_set = ImageNet_LT(data_folder, train=True, transform=train_transform, imb_factor=imb_factor)
    num_data = len(train_set)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, 
        shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = get_imagenet_lt_val_loader(val_batch_size, mean, std)
    return train_loader, test_loader, num_data

def get_imagenet_lt_val_loader(val_batch_size, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    test_transform = get_imagenet_lt_test_transform(mean, std)
    test_set = ImageNet_LT(data_folder, train=False, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(test_set,
        batch_size=val_batch_size, shuffle=False, num_workers=16, pin_memory=True)
    return test_loader
