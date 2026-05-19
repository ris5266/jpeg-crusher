<div align="center">

  <img src="icon.png" alt="logo" width="400px" height="400px"/>

# jpeg-crusher
</div>


### A small convolutional autoencoder that compresses 128×128 face images **better than JPEG at the same file size**: built with Python, [PyTorch](https://github.com/pytorch/pytorch), [LPIPS](https://github.com/richzhang/PerceptualSimilarity) and [pytorch-msssim](https://github.com/VainF/pytorch-msssim), trained on the [CelebA faces dataset](https://huggingface.co/datasets/tpremoli/CelebA-attrs)

<div align="center">

  ---
  [**The problem**](#the-problem-with-jpeg) | [**The solution**](#the-solution) | [**Install**](#install) | [**Results**](#results)

  ---

</div>

## The problem with JPEG

JPEG works the same way for every photo. It chops the image into 8×8 pixel blocks, runs a discrete cosine transform on each and quantizes away the fine high frequency detail people are least likely to notice [[1]](#references).
Therefore JPEG has no idea it's looking for example at a face, so it can't exploit the structure all faces share (two eyes, a nose, skin) and wastes bits describing what it could have known.
That's fine for large files, but shrink one too far and it breaks apart into blocky artifacts, since each 8×8 block is compressed on its own and the grid starts to show. For a 128×128 face, JPEG basically can't drop below ~0.48 bits per pixel without looking broken.

## The solution

Instead of one generic algorithm for all images, I trained a small convolutional autoencoder on a dataset full of faces. By learning what a face is, it is able to rebuild one from far fewer bits than JPEG, because it already knows the parts JPEG has to describe in full every time.

How the compressing works now:
1. **Encoder**: turns a **128×128×3** face into an **8×8×16** latent code.
2. **Quantize + pack:** the latent is **quantized** to integer levels and compressed with **zlib** into a byte blob.
3. **Decoder**: upsamples the latent back to a `128×128×3` image.

It's trained with MSE + LPIPS, so it's rewarded for looking right to a human rather than just matching pixels, which is exactly why it stays sharp where JPEG goes blocky. Training 50 epochs on the CelebA dataset took roughly 4 hours with 16 GB of GPU memory. 


<div align="center">

  <img src="assets/comparison.png" alt="original vs jpeg vs my encoder at the same file size" width="640px"/>

</div>

## Install

1. **Clone the repository**
```
git clone https://github.com/ris5266/jpeg-crusher.git
cd jpeg-crusher
```

2. **Install the dependencies**
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

3. **Download the dataset**: pulls CelebA from HuggingFace
```
python download_data.py
```

4. **Train the autoencoder**
```
python train.py
```

5. **Demo** on a single image
```
python demo.py --image face.jpg
```

## References

1. G. K. Wallace, "The JPEG still picture compression standard," *Communications of the ACM*, vol. 34, no. 4, pp. 30–44, April 1991. [doi:10.1145/103085.103089](https://doi.org/10.1145/103085.103089). The standard groups image samples into 8×8 blocks, applies a forward DCT to each, and quantizes the coefficients — "the goal of this processing step is to discard information which is not visually significant" (p. 34). It is a "general-purpose" method, "applicable to practically any kind of continuous-tone digital source image ... not be limited to classes of imagery with restrictions on scene content" (p. 31).
