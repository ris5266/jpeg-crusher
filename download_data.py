from datasets import load_dataset

# celeba dataset
HF_NAME = "tpremoli/CelebA-attrs"

def main():
    for split in ["train", "validation", "test"]:
        ds = load_dataset(HF_NAME, split=split)
        print(f"{split}: {len(ds)} images")
    print("done, celeba is cached and ready")

if __name__ == "__main__":
    main()
