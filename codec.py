import zlib
import numpy as np
import torch

# image -> compressed bytes
@torch.no_grad()
def encode(model, img, device):
    model.eval()
    img = img.unsqueeze(0).to(device)
    z = model.encoder(img)
    levels = model.quant.levels
    q = torch.round(z * (levels - 1)).clamp(0, levels - 1)
    arr = q.squeeze(0).byte().cpu().numpy()
    raw = arr.tobytes()
    comp = zlib.compress(raw, 9)
    return comp, arr.shape

# compressed bytes -> image
@torch.no_grad()
def decode(model, comp, shape, device):
    model.eval()
    raw = zlib.decompress(comp)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
    levels = model.quant.levels
    q = torch.from_numpy(arr).float().to(device) / (levels - 1)
    q = q.unsqueeze(0)
    out = model.decoder(q)
    return out.squeeze(0).clamp(0, 1)

def bpp(comp, image_size):
    return len(comp) * 8 / (image_size * image_size)
