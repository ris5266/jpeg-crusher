import os
import glob
import time
import yaml
import torch
import cv2
import numpy as np
import gradio as gr
import lpips
import torchvision.transforms as T
from PIL import Image

from model import AutoEncoder
from dataset import get_loaders
from train import run_epoch, load_config
import codec
from evaluate import to_pil, match_jpeg

CONFIG = "config.yaml"
CKPT_DIR = "checkpoints"
DEFAULT_CKPT = "checkpoints/model.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

_lpips = None
def get_lpips():
    global _lpips
    if _lpips is None:
        _lpips = lpips.LPIPS(net="vgg").to(device)
    return _lpips

# list all .pt models
def list_models():
    files = sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))
    if DEFAULT_CKPT in files:
        files.remove(DEFAULT_CKPT)
        files = [DEFAULT_CKPT] + files
    return [(os.path.basename(f), f) for f in files]


# find face and crop a square around it
_face_cascade = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))

def detect_face(pil):
    gray = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    # add some margin
    cx, cy = x + w / 2, y + h / 2
    half = max(w, h) * 0.7
    W, H = pil.size
    left = max(0, int(cx - half))
    top = max(0, int(cy - half))
    right = min(W, int(cx + half))
    bottom = min(H, int(cy + half))
    return pil.crop((left, top, right, bottom))


# crop to a face if there is one
def preprocess(pil, size):
    pil = pil.convert("RGB")
    face = detect_face(pil)
    if face is not None:
        tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
        return tf(face)
    # if no face found, use the image as it is
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()])
    return tf(pil)

# train new model
def do_train(epochs, lr, batch_size, weight_decay, progress=gr.Progress()):
    cfg = load_config(CONFIG)
    cfg["batch_size"] = int(batch_size)
    cfg["lr"] = float(lr)
    cfg["weight_decay"] = float(weight_decay)
    epochs = int(epochs)
    torch.manual_seed(cfg["seed"])

    train_loader, val_loader, _ = get_loaders(cfg)
    model = AutoEncoder(cfg["latent_channels"], cfg["quant_levels"]).to(device)
    lpips_fn = get_lpips()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    os.makedirs(CKPT_DIR, exist_ok=True)
    out_path = os.path.join(CKPT_DIR, "trained_" + time.strftime("%Y%m%d_%H%M%S") + ".pt")
    best = float("inf")

    for ep in progress.tqdm(range(epochs), desc="training"):
        tr = run_epoch(model, train_loader, lpips_fn, opt, cfg, device, train=True)
        with torch.no_grad():
            va = run_epoch(model, val_loader, lpips_fn, opt, cfg, device, train=False)
        sched.step()

        if va < best:
            best = va
            torch.save(model.state_dict(), out_path)

    if not os.path.exists(out_path):
        torch.save(model.state_dict(), out_path)

    models = list_models()
    msg = "done, saved " + out_path + "  (best val %.4f)" % best
    return msg, gr.update(choices=models, value=out_path)

def refresh_models():
    return gr.update(choices=list_models())

def compress(image, model_path):
    if image is None or not model_path:
        return None

    cfg = load_config(CONFIG)
    model = AutoEncoder(cfg["latent_channels"], cfg["quant_levels"]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    size = cfg["image_size"]
    img = preprocess(image, size)

    # my codec
    comp, shape = codec.encode(model, img, device)
    our_recon = codec.decode(model, comp, shape, device)

    # jpeg
    jpg_bytes, jpg_recon = match_jpeg(to_pil(img), len(comp))

    # side by side
    trip = Image.new("RGB", (size * 3, size))
    trip.paste(to_pil(img), (0, 0))
    trip.paste(to_pil(jpg_recon), (size, 0))
    trip.paste(to_pil(our_recon), (size * 2, 0))
    return trip


with gr.Blocks(title="jpeg-crusher") as demo:
    gr.Markdown("# jpeg-crusher\nTrain a face compressor, pick a model and crush an image.")

    with gr.Accordion("1. Train a model (optional)", open=False):
        gr.Markdown("Tweak the settings and train. The result shows up in the model list below.")
        with gr.Row():
            epochs = gr.Slider(1, 100, value=50, step=1, label="epochs")
            lr = gr.Number(value=0.0002, label="learning rate")
            batch_size = gr.Number(value=128, label="batch size")
            weight_decay = gr.Number(value=0.00001, label="weight decay")
        train_btn = gr.Button("train", variant="primary")
        train_status = gr.Textbox(label="status", interactive=False)

    gr.Markdown("## 2. Pick a model")
    with gr.Row():
        model_dd = gr.Dropdown(choices=list_models(), value=DEFAULT_CKPT, label="model", scale=4)
        refresh_btn = gr.Button("refresh", scale=1)

    gr.Markdown("## 3. Compress an image")
    with gr.Row():
        in_img = gr.Image(type="pil", label="upload a face")
        out_img = gr.Image(label="original | JPEG | my autoencoder")
    run_btn = gr.Button("compress", variant="primary")

    train_btn.click(do_train, [epochs, lr, batch_size, weight_decay], [train_status, model_dd])
    refresh_btn.click(refresh_models, None, model_dd)
    run_btn.click(compress, [in_img, model_dd], out_img)


if __name__ == "__main__":
    demo.launch()