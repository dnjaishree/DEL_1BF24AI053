

from datasets import load_dataset
from huggingface_hub import HfApi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent

api = HfApi()
print("Hugging Face Hub connected successfully!")

print("\nLoading CIFAR-10 dataset...")

dataset = load_dataset("uoft-cs/cifar10")

print("\nDataset Information:")
print(dataset)

print("\nTraining samples:", len(dataset["train"]))
print("Test samples:", len(dataset["test"]))

print("\nDataset Features:")
print(dataset["train"].features)

labels = dataset["train"].features["label"].names
print("\nClass Labels:")
print(labels)

plt.figure(figsize=(12, 6))

for i in range(10):
    sample = dataset["train"][i]

    plt.subplot(2, 5, i + 1)
    plt.imshow(sample["img"])
    plt.title(labels[sample["label"]])
    plt.axis("off")

plt.suptitle("CIFAR-10 Dataset Samples")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cifar10_samples.png")
print("Sample images saved as cifar10_samples.png")

print("\nDataset Card:")
print(dataset["train"].info.description[:1000])

print("\nHugging Face Model Cards can be explored at:")
print("https://huggingface.co/models")

print("\nProgram 1 completed successfully!")
