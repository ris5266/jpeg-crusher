import os
import argparse
import yaml
import torch
import torch.nn as nn
import lpips
from tqdm import tqdm

from model import AutoEncoder
from dataset import get_loaders

try:
    from pytorch_msssim import ms_ssim
    HAS_MSSSIM = True
except Exception:
    HAS_MSSSIM = False

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def run_epoch(model, loader, lpips_fn, opt, cfg, device, train, limit=None):
    model.train() if train else model.eval()
    mse_fn = nn.MSELoss()
    total = 0.0
    n = 0
    for i, (img, _) in enumerate(tqdm(loader, leave=False)):
        if limit is not None and i >= limit:
            break
        img = img.to(device)

        out = model(img)
        mse = mse_fn(out, img)

        perc = lpips_fn(out, img, normalize=True).mean()
        loss = cfg["mse_weight"] * mse + cfg["lpips_weight"] * perc
        if cfg["msssim_weight"] > 0 and HAS_MSSSIM:
            loss = loss + cfg["msssim_weight"] * (1 - ms_ssim(out, img, data_range=1.0))

        if train:
            opt.zero_grad()
            loss.backward()  # backprop
            opt.step()

        total += loss.item()
        n += 1
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    epochs = args.epochs if args.epochs is not None else cfg["epochs"]
    limit = None
    if args.smoke:
        epochs = 1
        limit = 5

    train_loader, val_loader, _ = get_loaders(cfg)

    model = AutoEncoder(cfg["latent_channels"], cfg["quant_levels"]).to(device)
    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    os.makedirs(cfg["runs_dir"], exist_ok=True)
    os.makedirs(os.path.dirname(cfg["checkpoint"]), exist_ok=True)

    train_curve = []
    val_curve = []
    best_val = float("inf")
    bad_epochs = 0

    for ep in range(epochs):
        tr = run_epoch(model, train_loader, lpips_fn, opt, cfg, device, train=True, limit=limit)
        with torch.no_grad():
            va = run_epoch(model, val_loader, lpips_fn, opt, cfg, device, train=False, limit=limit)
        sched.step()
        train_curve.append(tr)
        val_curve.append(va)
        print(f"epoch {ep+1}/{epochs}  train {tr:.4f}  val {va:.4f}")

        # save the best model
        if va < best_val:
            best_val = va
            bad_epochs = 0
            torch.save(model.state_dict(), cfg["checkpoint"])
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["early_stop_patience"]:
                print("early stopping")
                break

    with open(os.path.join(cfg["runs_dir"], "curves.txt"), "w") as f:
        for t, v in zip(train_curve, val_curve):
            f.write(f"{t}\t{v}\n")
    print("training done, best val", best_val)


if __name__ == "__main__":
    main()
