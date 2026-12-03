import argparse
import os
import shutil


def main(root):
    val_dir = os.path.join(root, "val")
    img_dir = os.path.join(val_dir, "images")
    ann_file = os.path.join(val_dir, "val_annotations.txt")
    if not os.path.isdir(img_dir):
        print("'{}' not found. The validation set seems to be prepared already.".format(img_dir))
        return

    with open(ann_file) as f:
        annotations = [line.split("\t")[:2] for line in f if line.strip()]

    for file_name, wnid in annotations:
        cls_dir = os.path.join(val_dir, wnid)
        os.makedirs(cls_dir, exist_ok=True)
        shutil.move(os.path.join(img_dir, file_name), os.path.join(cls_dir, file_name))
    os.rmdir(img_dir)
    print("Moved {} validation images into {} class folders.".format(
        len(annotations), len(set(wnid for _, wnid in annotations))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="data/tiny-imagenet-200")
    args = parser.parse_args()
    main(args.root)
