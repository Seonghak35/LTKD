# LTKD
**Distilling Balanced Knowledge from a Biased Teacher**

Seonghak Kim

This provides an implementation of the code for "[Distilling Balanced Knowledge from a Biased Teacher](https://seonghak35.github.io/ltkd/)", presented at _CVPR 2026_.

## Installation

Environments:

- Python 3.8
- PyTorch 1.10.0
- torchvision 0.11.0

Install the package:

```
pip install -r requirements.txt
python setup.py develop
```

## Getting started

0. Dataset

- CIFAR-100 is downloaded automatically to `data/`.

- Tiny-ImageNet must be downloaded to `data/`, and its validation set re-organized into class folders.

  ```bash
  mkdir -p data && cd data
  wget http://cs231n.stanford.edu/tiny-imagenet-200.zip
  unzip tiny-imagenet-200.zip && cd ..
  python tools/prepare_tiny_imagenet.py --root data/tiny-imagenet-200
  ```

- ImageNet must be placed at `data/imagenet`, with the standard `train/` and `val/` class folders.


1. Evaluation

- The weights of the teacher models can be downloaded from the [releases](https://github.com/Seonghak35/LTKD/releases/tag/teachers). Extract them to `download_ckpts/`.

  ```
  download_ckpts
  ├── cifar_teachers            # CIFAR-100-LT
  ├── tiny_imagenet_teachers    # TinyImageNet-LT
  └── imagenet_teachers         # ImageNet-LT
      └── <teacher>_vanilla/imb_fac_<imbalance factor>/seed_<seed>/*.pth
  ```

- You can evaluate the performance.

  ```bash
  # CIFAR-100-LT
  python tools/eval.py -m resnet32x4 -d cifar100_lt -c download_ckpts/cifar_teachers/resnet32x4_vanilla/imb_fac_0.1/seed_42/ckpt_epoch_240.pth

  # TinyImageNet-LT
  python tools/eval.py -m resnet32x4 -d tiny_imagenet_lt -c download_ckpts/tiny_imagenet_teachers/resnet32x4_vanilla/imb_fac_0.1/seed_42/ckpt_epoch_240.pth

  # ImageNet-LT
  python tools/eval.py -m ResNet34 -d imagenet_lt -c download_ckpts/imagenet_teachers/ResNet34_vanilla/imb_fac_0.1/seed_42/pretrained.pth
  ```


2. Training

- Using the teacher weights in `download_ckpts/`, you can train the student models with LTKD. The teacher that matches the imbalance factor of the config and the seed (`42`, `100`, or `123`) is loaded automatically.

  ```bash
  # CIFAR-100-LT
  python tools/train.py --cfg configs/cifar100_lt/ltkd/res32x4_res8x4/imb_fac_01.yaml --seed 42

  # TinyImageNet-LT
  python tools/train.py --cfg configs/tiny_imagenet_lt/ltkd/res32x4_res8x4/imb_fac_01.yaml --seed 42

  # ImageNet-LT
  python tools/train.py --cfg configs/imagenet_lt/r34_r18/ltkd/imb_fac_01.yaml --seed 42
  ```

- The configs can be overridden from the command line.

  ```bash
  python tools/train.py --cfg configs/cifar100_lt/ltkd/res32x4_res8x4/imb_fac_01.yaml LTKD.INTER 6.0 LTKD.INTRA 6.0
  ```

## Citation

Please consider citing **LTKD** in your publications if it helps your research.

```bib
@inproceedings{kim2026distilling,
  author={Kim, Seonghak},
  title={Distilling balanced knowledge from a biased teacher},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026},
  pages={18032--18041}
}
```

## Acknowledgement

This code is built on [mdistiller](<https://github.com/megvii-research/mdistiller>).

Thanks to the contributors of mdistiller for their exceptional efforts.
