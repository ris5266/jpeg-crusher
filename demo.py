import argparse
import yaml
import torch
from PIL import Image
import torchvision.transforms as T
import lpips
from pytorch_msssim import ssim as ssim_fn

from model import AutoEncoder
import codec
from evaluate import to_pil, psnr, match_jpeg


# open image and 128x128 face crop
def load_image(path, size):
    img = Image.open(path).convert("RGB")
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()])
    return tf(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="demo_result.png")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoEncoder(cfg["latent_channels"], cfg["quant_levels"]).to(device)
    model.load_state_dict(torch.load(cfg["checkpoint"], map_location=device))
    model.eval()
    lpips_fn = lpips.LPIPS(net="vgg").to(device)

    img = load_image(args.image, cfg["image_size"])
    orig = img.to(device)

    # my compression
    comp, shape = codec.encode(model, img, device)
    our_recon = codec.decode(model, comp, shape, device)
    our_bpp = codec.bpp(comp, cfg["image_size"])

    # jpeg at the same file size
    jpg_bytes, jpg_recon = match_jpeg(to_pil(img), len(comp))
    jpg_recon = jpg_recon.to(device)

    # numbers
    a = orig.unsqueeze(0)
    print(f"file size: {len(comp)} bytes  ({our_bpp:.3f} bpp)")
    print(f"{'method':6} {'psnr':>7} {'ssim':>7} {'lpips':>7}")
    for name, recon in [("ours", our_recon), ("jpeg", jpg_recon)]:
        r = recon.unsqueeze(0)
        print(f"{name:6} {psnr(orig, recon):7.2f} "
              f"{ssim_fn(r, a, data_range=1.0).item():7.3f} "
              f"{lpips_fn(r, a, normalize=True).item():7.3f}")

    s = cfg["image_size"]
    trip = Image.new("RGB", (s * 3, s))
    trip.paste(to_pil(img), (0, 0))
    trip.paste(to_pil(jpg_recon), (s, 0))
    trip.paste(to_pil(our_recon), (s * 2, 0))
    trip.save(args.out)
    print("saved", args.out, "(original | jpeg | ours)")


if __name__ == "__main__":
    main()
