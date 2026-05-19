import os
import io
import argparse
import yaml
import torch
import numpy as np
from PIL import Image
import lpips
from pytorch_msssim import ssim as ssim_fn

from model import AutoEncoder
from dataset import get_dataset
import codec

def to_pil(t):
    arr = (t.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    arr = np.transpose(arr, (1, 2, 0))
    return Image.fromarray(arr)

def to_tensor(img):
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)))

def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    if mse == 0:
        return 99.0
    return 10 * np.log10(1.0 / mse)

# how many bytes does jpeg use at this quality
def jpeg_size(pil, q):
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=q)
    return buf.getvalue()


# find the jpeg quality that gets closest to target_bytes
def match_jpeg(pil, target_bytes):
    lo, hi = 1, 95
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        size = len(jpeg_size(pil, mid))
        if size <= target_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    data = jpeg_size(pil, best)
    recon = Image.open(io.BytesIO(data)).convert("RGB")
    return len(data), to_tensor(recon)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--num", type=int, default=500)
    ap.add_argument("--triptychs", type=int, default=5)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoEncoder(cfg["latent_channels"], cfg["quant_levels"]).to(device)
    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device))
    model.eval()
    lpips_fn = lpips.LPIPS(net="vgg").to(device)

    test_set = get_dataset(cfg, "test", train=False)
    os.makedirs("results", exist_ok=True)

    # metrics
    ours = {"bpp": [], "psnr": [], "ssim": [], "lpips": []}
    jpg = {"bpp": [], "psnr": [], "ssim": [], "lpips": []}

    n = min(args.num, len(test_set))
    for i in range(n):
        img, _ = test_set[i]
        orig = img.to(device)

        # my codec
        comp, shape = codec.encode(model, img, device)
        our_recon = codec.decode(model, comp, shape, device)
        our_bpp = codec.bpp(comp, cfg["image_size"])

        # jpeg match bytes
        jpg_bytes, jpg_recon = match_jpeg(to_pil(img), len(comp))
        jpg_recon = jpg_recon.to(device)
        jpg_bpp = jpg_bytes * 8 / (cfg["image_size"] ** 2)

        a = orig.unsqueeze(0)
        for name, recon, bppv, store in [("ours", our_recon, our_bpp, ours),
                                         ("jpg", jpg_recon, jpg_bpp, jpg)]:
            r = recon.unsqueeze(0)
            store["bpp"].append(bppv)
            store["psnr"].append(psnr(orig, recon))
            store["ssim"].append(ssim_fn(r, a, data_range=1.0).item())
            store["lpips"].append(lpips_fn(r, a, normalize=True).item())

        # side-by-sides
        if i < args.triptychs:
            trip = Image.new("RGB", (cfg["image_size"] * 3, cfg["image_size"]))
            trip.paste(to_pil(img), (0, 0))
            trip.paste(to_pil(jpg_recon), (cfg["image_size"], 0))
            trip.paste(to_pil(our_recon), (cfg["image_size"] * 2, 0))
            trip.save(f"results/triptych_{i}.png")

    # print table
    def avg(x):
        return sum(x) / len(x)

    print(f"scored {n} test images")
    print(f"{'method':6} {'bpp':>7} {'psnr':>7} {'ssim':>7} {'lpips':>7}")
    for name, store in [("ours", ours), ("jpeg", jpg)]:
        print(f"{name:6} {avg(store['bpp']):7.3f} {avg(store['psnr']):7.2f} "
              f"{avg(store['ssim']):7.3f} {avg(store['lpips']):7.3f}")


if __name__ == "__main__":
    main()
