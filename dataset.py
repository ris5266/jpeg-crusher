import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset

HF_NAME = "tpremoli/CelebA-attrs"

def make_transform(image_size, train):
    steps = [T.CenterCrop(178), T.Resize(image_size)]
    if train:
        steps.append(T.RandomHorizontalFlip())
    steps.append(T.ToTensor())
    return T.Compose(steps)

class CelebaFaces(Dataset):
    def __init__(self, split, image_size, train):
        self.data = load_dataset(HF_NAME, split=split)
        self.tf = make_transform(image_size, train)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        img = self.data[i]["image"].convert("RGB")
        return self.tf(img), 0

def get_dataset(cfg, split, train):
    return CelebaFaces(split, cfg["image_size"], train)

def get_loaders(cfg):
    train_set = get_dataset(cfg, "train", train=True)
    val_set = get_dataset(cfg, "validation", train=False)
    test_set = get_dataset(cfg, "test", train=False)

    ctx = "fork" if cfg["num_workers"] > 0 else None
    keep = cfg["num_workers"] > 0
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True, multiprocessing_context=ctx, persistent_workers=keep)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], multiprocessing_context=ctx, persistent_workers=keep)
    test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], multiprocessing_context=ctx, persistent_workers=keep)
    return train_loader, val_loader, test_loader
