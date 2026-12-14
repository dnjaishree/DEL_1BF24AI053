
import re
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import load_dataset
from collections import Counter
from torch.utils.data import Dataset, DataLoader

# -------------------------------
# 1. Configuration
# -------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LENGTH = 100
VOCAB_SIZE = 15000
BATCH_SIZE = 64
EPOCHS = 3

print("Using device:", DEVICE)

# -------------------------------
# 2. Load AG News dataset
# -------------------------------

print("\nLoading AG News dataset...")

dataset = load_dataset("fancyzhx/ag_news")

train_data = dataset["train"].shuffle(seed=SEED).select(range(5000))
test_data = dataset["test"].shuffle(seed=SEED).select(range(1000))

print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))

# -------------------------------
# 3. Tokenization
# -------------------------------

def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())


# Build vocabulary using training text
word_counts = Counter()

for item in train_data:
    word_counts.update(tokenize(item["text"]))

vocab = {"<PAD>": 0, "<UNK>": 1}

for word, count in word_counts.most_common(VOCAB_SIZE - 2):
    vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))


def encode_text(text):
    tokens = tokenize(text)

    ids = [vocab.get(word, 1) for word in tokens]

    ids = ids[:MAX_LENGTH]

    ids += [0] * (MAX_LENGTH - len(ids))

    return ids


# -------------------------------
# 4. Spelling error augmentation
# -------------------------------

def add_typo(word):
    if len(word) < 4:
        return word

    operation = random.choice(["delete", "swap", "replace"])

    index = random.randint(1, len(word) - 2)

    if operation == "delete":
        return word[:index] + word[index + 1:]

    elif operation == "swap":
        return (
            word[:index] +
            word[index + 1] +
            word[index] +
            word[index + 2:]
        )

    else:
        letters = "abcdefghijklmnopqrstuvwxyz"
        replacement = random.choice(letters)
        return word[:index] + replacement + word[index + 1:]


def corrupt_text(text):
    words = tokenize(text)

    for i in range(len(words)):
        if random.random() < 0.15:
            words[i] = add_typo(words[i])

    return " ".join(words)


# -------------------------------
# 5. Prepare PyTorch dataset
# -------------------------------

class NewsDataset(Dataset):

    def __init__(self, data, augment=False):
        self.data = data
        self.augment = augment

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        text = self.data[index]["text"]
        label = self.data[index]["label"]

        if self.augment and random.random() < 0.5:
            text = corrupt_text(text)

        ids = encode_text(text)

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )


# -------------------------------
# 6. Mean pooled embedding model
# -------------------------------

class MeanPoolingModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            len(vocab), 100, padding_idx=0
        )

        self.fc = nn.Linear(100, 4)

    def forward(self, x):

        embeddings = self.embedding(x)

        mask = (x != 0).unsqueeze(-1)

        embeddings = embeddings * mask

        pooled = embeddings.sum(dim=1)

        lengths = mask.sum(dim=1).clamp(min=1)

        pooled = pooled / lengths

        return self.fc(pooled)


# -------------------------------
# 7. Multi-kernel 1D CNN
# -------------------------------

class MultiKernelCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            len(vocab), 100, padding_idx=0
        )

        self.convs = nn.ModuleList([
            nn.Conv1d(100, 64, kernel_size=3, padding=1),
            nn.Conv1d(100, 64, kernel_size=4, padding=2),
            nn.Conv1d(100, 64, kernel_size=5, padding=2)
        ])

        self.fc = nn.Linear(64 * 3, 4)

        self.relu = nn.ReLU()

    def forward(self, x):

        embedded = self.embedding(x)

        embedded = embedded.transpose(1, 2)

        features = []

        for conv in self.convs:

            output = self.relu(conv(embedded))

            pooled = torch.max(output, dim=2)[0]

            features.append(pooled)

        combined = torch.cat(features, dim=1)

        return self.fc(combined)


# -------------------------------
# 8. Training and evaluation
# -------------------------------

def train_model(model, train_loader, epochs):

    model.to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )


def evaluate_model(model, loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    return 100 * correct / total


# -------------------------------
# 9. Create data loaders
# -------------------------------

train_clean = DataLoader(
    NewsDataset(train_data),
    batch_size=BATCH_SIZE,
    shuffle=True
)

train_augmented = DataLoader(
    NewsDataset(train_data, augment=True),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_clean = DataLoader(
    NewsDataset(test_data),
    batch_size=BATCH_SIZE
)

test_typos = DataLoader(
    NewsDataset(
        [
            {
                "text": corrupt_text(item["text"]),
                "label": item["label"]
            }
            for item in test_data
        ]
    ),
    batch_size=BATCH_SIZE
)


# -------------------------------
# 10. Experiment 1: Baseline
# -------------------------------

print("\nTraining Mean Pooling Baseline...")

baseline = MeanPoolingModel()

train_model(baseline, train_clean, EPOCHS)

baseline_accuracy = evaluate_model(baseline, test_clean)

print("Baseline Accuracy:", baseline_accuracy)


# -------------------------------
# 11. Experiment 2: CNN without extension
# -------------------------------

print("\nTraining Multi-Kernel CNN...")

cnn_clean = MultiKernelCNN()

train_model(cnn_clean, train_clean, EPOCHS)

cnn_accuracy = evaluate_model(cnn_clean, test_clean)
cnn_typo_accuracy = evaluate_model(cnn_clean, test_typos)

print("CNN Clean Accuracy:", cnn_accuracy)
print("CNN Typo Accuracy:", cnn_typo_accuracy)


# -------------------------------
# 12. Experiment 3: CNN with extension
# -------------------------------

print("\nTraining CNN with Spelling Error Augmentation...")

cnn_augmented = MultiKernelCNN()

train_model(cnn_augmented, train_augmented, EPOCHS)

augmented_accuracy = evaluate_model(
    cnn_augmented, test_clean
)

augmented_typo_accuracy = evaluate_model(
    cnn_augmented, test_typos
)

print("Augmented CNN Clean Accuracy:", augmented_accuracy)
print("Augmented CNN Typo Accuracy:", augmented_typo_accuracy)


# -------------------------------
# 13. Ablation comparison
# -------------------------------

models = [
    "Mean Pooling",
    "CNN",
    "CNN + Typo Augmentation"
]

clean_scores = [
    baseline_accuracy,
    cnn_accuracy,
    augmented_accuracy
]

typo_scores = [
    evaluate_model(baseline, test_typos),
    cnn_typo_accuracy,
    augmented_typo_accuracy
]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    clean_scores,
    width,
    label="Clean Test Data"
)

plt.bar(
    x + width / 2,
    typo_scores,
    width,
    label="Typo Test Data"
)

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("AG News: Model and Ablation Comparison")
plt.xticks(x, models, rotation=10)
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig("ag_news_ablation.png")

print("\nComparison graph saved as ag_news_ablation.png")
print("\nProgram 6 completed successfully!")