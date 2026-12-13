import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Data augmentation
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# Load CIFAR-10
train_data = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True,
    transform=train_transform
)

test_data = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True,
    transform=test_transform
)

# Use a small subset for faster CPU training
train_data = Subset(train_data, range(2000))
test_data = Subset(test_data, range(500))

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64)

# Plain CNN
class PlainCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# Residual block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels, 3, padding=1
        )
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels, channels, 3, padding=1
        )
        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = out + identity
        return self.relu(out)


# Residual CNN
class ResidualCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.residual = ResidualBlock(32)

        self.features = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.initial(x)
        x = self.residual(x)
        x = self.features(x)
        return self.classifier(x)


# Training function
def train_model(model, name, epochs=2):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"{name} | Epoch {epoch+1}/{epochs} | "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

    # Evaluation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(f"{name} Test Accuracy: {accuracy:.2f}%\n")

    return model, accuracy


# Compare models
plain_model, plain_accuracy = train_model(
    PlainCNN(), "Plain CNN"
)

residual_model, residual_accuracy = train_model(
    ResidualCNN(), "Residual CNN"
)

print("FINAL COMPARISON")
print("Plain CNN Accuracy:", round(plain_accuracy, 2), "%")
print("Residual CNN Accuracy:", round(residual_accuracy, 2), "%")

torch.save(residual_model.state_dict(), "residual_cnn.pth")

print("\nProgram 5 - Part 1 completed!")


# ==========================================
# PART 2: TRANSFER LEARNING WITH MOBILENETV3
# ==========================================

print("\nLoading pretrained MobileNetV3-Small...")

# Image transformations
pretrained_train_transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

pretrained_test_transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])

# Load CIFAR-10
transfer_train = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=pretrained_train_transform
)

transfer_test = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=pretrained_test_transform
)

# Small subset for faster training
transfer_train = Subset(transfer_train, range(1000))
transfer_test = Subset(transfer_test, range(300))

transfer_train_loader = DataLoader(
    transfer_train, batch_size=32, shuffle=True
)

transfer_test_loader = DataLoader(
    transfer_test, batch_size=32, shuffle=False
)


# Function to create pretrained model
def create_mobilenet():

    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(weights=weights)

    # Change output layer to 10 CIFAR-10 classes
    model.classifier[3] = nn.Linear(1024, 10)

    return model


# Training and evaluation function
def transfer_learning(model, name, epochs=1):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001
    )

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for images, labels in transfer_train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"{name} | Epoch {epoch+1}/{epochs} | "
            f"Loss: {total_loss / len(transfer_train_loader):.4f}"
        )

    # Evaluation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in transfer_test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(f"{name} Accuracy: {accuracy:.2f}%\n")

    return model, accuracy


# ------------------------------------------
# Experiment 1: Frozen Feature Extraction
# ------------------------------------------

print("\nFROZEN FEATURE EXTRACTION")

frozen_model = create_mobilenet()

# Freeze all feature extraction layers
for param in frozen_model.features.parameters():
    param.requires_grad = False

frozen_model, frozen_accuracy = transfer_learning(
    frozen_model,
    "Frozen MobileNetV3"
)


# ------------------------------------------
# Experiment 2: Partial Fine-Tuning
# ------------------------------------------

print("\nPARTIAL FINE-TUNING")

finetune_model = create_mobilenet()

# Freeze all feature layers first
for param in finetune_model.features.parameters():
    param.requires_grad = False

# Unfreeze the final feature block
for param in finetune_model.features[-2:].parameters():
    param.requires_grad = True

finetune_model, finetune_accuracy = transfer_learning(
    finetune_model,
    "Partial Fine-Tuned MobileNetV3"
)


# ------------------------------------------
# Compare Results
# ------------------------------------------

print("\nTRANSFER LEARNING COMPARISON")

print("Frozen Feature Extraction:",
      round(frozen_accuracy, 2), "%")

print("Partial Fine-Tuning:",
      round(finetune_accuracy, 2), "%")

plt.figure(figsize=(7, 5))

plt.bar(
    ["Frozen Features", "Partial Fine-Tuning"],
    [frozen_accuracy, finetune_accuracy]
)

plt.ylabel("Test Accuracy (%)")
plt.title("Transfer Learning Comparison")
plt.savefig("transfer_learning_comparison.png")
print("Comparison graph saved successfully!")

print("\nTransfer Learning completed!")


# ==========================================
# PART 3: FEATURE MAP VISUALIZATION
# ==========================================

print("\nGenerating Feature Maps...")

# Get one test image
images, labels = next(iter(transfer_test_loader))

sample_image = images[0:1].to(device)

# Get feature maps from MobileNetV3
finetune_model.eval()

with torch.no_grad():
    feature_maps = finetune_model.features(sample_image)

# Display first 16 feature maps
plt.figure(figsize=(10, 10))

for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(
        feature_maps[0, i].cpu().numpy(),
        cmap="viridis"
    )
    plt.axis("off")
    plt.title(f"Map {i+1}")

plt.suptitle("MobileNetV3 Feature Maps")
plt.tight_layout()
plt.savefig("feature_maps.png")

print("Feature maps saved as feature_maps.png")


# ==========================================
# PART 4: GRAD-CAM VISUALIZATION
# ==========================================

print("\nGenerating Grad-CAM...")

# Store activations and gradients
activations = []
gradients = []

# Target convolutional layer
target_layer = finetune_model.features[-1]

def forward_hook(module, input, output):
    activations.append(output)

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])

# Register hooks
forward_handle = target_layer.register_forward_hook(forward_hook)
backward_handle = target_layer.register_full_backward_hook(backward_hook)

# Forward pass
finetune_model.eval()
finetune_model.zero_grad()

output = finetune_model(sample_image)

# Predicted class
predicted_class = output.argmax(dim=1).item()

# Backward pass
score = output[0, predicted_class]
score.backward()

# Get activations and gradients
activation = activations[0]
gradient = gradients[0]

# Calculate Grad-CAM weights
weights = gradient.mean(dim=(2, 3), keepdim=True)

# Generate heatmap
cam = (weights * activation).sum(dim=1, keepdim=True)
cam = torch.relu(cam)

# Normalize heatmap
cam = cam - cam.min()
cam = cam / (cam.max() + 1e-8)

# Resize heatmap
cam = torch.nn.functional.interpolate(
    cam,
    size=(96, 96),
    mode="bilinear",
    align_corners=False
)

heatmap = cam[0, 0].detach().cpu().numpy()

# Convert original image for visualization
original_image = sample_image[0].detach().cpu().permute(1, 2, 0).numpy()

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

original_image = original_image * std + mean
original_image = np.clip(original_image, 0, 1)

# Display Grad-CAM
plt.figure(figsize=(10, 4))

plt.subplot(1, 3, 1)
plt.imshow(original_image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(original_image)
plt.imshow(heatmap, cmap="jet", alpha=0.4)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.tight_layout()
plt.savefig("gradcam_visualization.png")

# Remove hooks
forward_handle.remove()
backward_handle.remove()

print("Grad-CAM saved as gradcam_visualization.png")

print("\nALL PARTS COMPLETED SUCCESSFULLY!")
