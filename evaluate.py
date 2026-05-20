import os
import io
import argparse
import yaml
import torch
import numpy as np
from PIL import Image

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
    ap.add_argument("--num", type=int, default=5)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoEncoder(cfg["latent_channels"], cfg["quant_levels"]).to(device)
    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device))
    model.eval()

    test_set = get_dataset(cfg, "test", train=False)
    os.makedirs("results", exist_ok=True)

    n = min(args.num, len(test_set))
    for i in range(n):
        img, _ = test_set[i]

        # my codec
        comp, shape = codec.encode(model, img, device)
        our_recon = codec.decode(model, comp, shape, device)

        # jpeg at the same file size
        jpg_bytes, jpg_recon = match_jpeg(to_pil(img), len(comp))

        # side-by-sides
        s = cfg["image_size"]
        trip = Image.new("RGB", (s * 3, s))
        trip.paste(to_pil(img), (0, 0))
        trip.paste(to_pil(jpg_recon), (s, 0))
        trip.paste(to_pil(our_recon), (s * 2, 0))
        trip.save(f"results/triptych_{i}.png")

    print(f"saved {n} triptychs to results/")


if __name__ == "__main__":
    main()
