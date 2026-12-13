
# 1. INTRODUCTION TO HUGGING FACE HUB AND CIFAR-10

from datasets import load_dataset
from huggingface_hub import HfApi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Display Hugging Face Hub information
api = HfApi()
print("Hugging Face Hub connected successfully!")

# Load CIFAR-10 dataset
print("\nLoading CIFAR-10 dataset...")

dataset = load_dataset("uoft-cs/cifar10")

# Display dataset information
print("\nDataset Information:")
print(dataset)

print("\nTraining samples:", len(dataset["train"]))
print("Test samples:", len(dataset["test"]))

# Display dataset features
print("\nDataset Features:")
print(dataset["train"].features)

# Display class labels
labels = dataset["train"].features["label"].names
print("\nClass Labels:")
print(labels)

# Display sample images
plt.figure(figsize=(12, 6))

for i in range(10):
    sample = dataset["train"][i]

    plt.subplot(2, 5, i + 1)
    plt.imshow(sample["img"])
    plt.title(labels[sample["label"]])
    plt.axis("off")

plt.suptitle("CIFAR-10 Dataset Samples")
plt.tight_layout()
plt.savefig("cifar10_samples.png")
print("Sample images saved as cifar10_samples.png")

# Dataset and model card information
print("\nDataset Card:")
print(dataset["train"].info.description[:1000])

print("\nHugging Face Model Cards can be explored at:")
print("https://huggingface.co/models")

print("\nProgram 1 completed successfully!")
