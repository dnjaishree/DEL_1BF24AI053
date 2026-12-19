
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

train_dataset = torchvision.datasets.CIFAR10(
    root=str(DATA_DIR), train=True, download=True, transform=train_transform
)
validation_dataset = torchvision.datasets.CIFAR10(
    root=str(DATA_DIR), train=True, download=True, transform=transform
)

rng = np.random.default_rng(42)
indices = rng.permutation(len(train_dataset))
validation_size = int(0.1 * len(indices))
validation_indices = indices[:validation_size].tolist()
training_indices = indices[validation_size:].tolist()
train_dataset = Subset(train_dataset, training_indices)
validation_dataset = Subset(validation_dataset, validation_indices)

test_dataset = torchvision.datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=128)

test_loader = DataLoader(
    test_dataset, batch_size=64, shuffle=False
)

class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5
train_losses = []
validation_losses = []
validation_accuracies = []

for epoch in range(epochs):

    running_loss = 0.0

    model.train()

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    epoch_train_loss = running_loss / len(train_loader)
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for images, labels in validation_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_loss_sum += criterion(outputs, labels).item()
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    epoch_val_loss = val_loss_sum / len(validation_loader)
    epoch_val_accuracy = 100 * val_correct / val_total
    train_losses.append(epoch_train_loss)
    validation_losses.append(epoch_val_loss)
    validation_accuracies.append(epoch_val_accuracy)
    print(
        f"Epoch [{epoch+1}/{epochs}], train loss: {epoch_train_loss:.4f}, "
        f"validation loss: {epoch_val_loss:.4f}, "
        f"validation accuracy: {epoch_val_accuracy:.2f}%"
    )

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train")
plt.plot(validation_losses, label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.legend()
plt.title("CIFAR-10 loss")
plt.subplot(1, 2, 2)
plt.plot(validation_accuracies, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Validation accuracy")
plt.tight_layout()
plt.savefig(str(SCRIPT_DIR / "cifar10_learning_curves.png"), dpi=150)
print("Learning curves saved as cifar10_learning_curves.png")

model.eval()

correct = 0
total = 0
all_predictions = []
all_targets = []
example_images = None
example_predictions = None
example_targets = None

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        all_predictions.extend(predicted.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())
        if example_images is None:
            example_images = images[:10].cpu()
            example_predictions = predicted[:10].cpu()
            example_targets = labels[:10].cpu()

accuracy = 100 * correct / total

print("\nTest Accuracy:", round(accuracy, 2), "%")

class_names = train_dataset.dataset.classes
cm = confusion_matrix(all_targets, all_predictions, labels=range(len(class_names)))
display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(9, 9))
display.plot(ax=ax, xticks_rotation=45, colorbar=False, values_format="d")
ax.set_title("CIFAR-10 test confusion matrix")
fig.tight_layout()
fig.savefig(str(SCRIPT_DIR / "cifar10_confusion_matrix.png"), dpi=150)
print("Confusion matrix saved as cifar10_confusion_matrix.png")

images_to_show = example_images * 0.5 + 0.5
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    image = images_to_show[i].permute(1, 2, 0).numpy().clip(0, 1)
    ax.imshow(image)
    ax.set_title(f"pred: {class_names[example_predictions[i]]}\ntrue: {class_names[example_targets[i]]}", fontsize=8)
    ax.axis("off")
fig.suptitle("CIFAR-10 test predictions")
fig.tight_layout()
fig.savefig(str(SCRIPT_DIR / "cifar10_predictions.png"), dpi=150)
print("Example predictions saved as cifar10_predictions.png")

torch.save(model.state_dict(), SCRIPT_DIR / "cifar10_cnn.pth")

print("Model saved successfully!")
print("Program 4 completed successfully!")