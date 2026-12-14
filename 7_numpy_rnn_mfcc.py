import os
import zipfile
import urllib.request
import numpy as np
import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASET_PATH = "data/free-spoken-digit-dataset-master/recordings"

if not os.path.exists(DATASET_PATH):
    print("Downloading spoken digit dataset...")

    os.makedirs("data", exist_ok=True)

    url = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"

    zip_path = "data/fsdd.zip"

    urllib.request.urlretrieve(url, zip_path)

    print("Extracting dataset...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall("data")

    os.remove(zip_path)

    print("Dataset downloaded and extracted!")

print("Dataset ready!")


# Load audio and extract MFCC features
def extract_mfcc(file_path, max_length=40):
    audio, sr = librosa.load(file_path, sr=8000)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13,
        n_fft=256,
        hop_length=128
    )

    # Make all sequences the same length
    if mfcc.shape[1] < max_length:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, max_length - mfcc.shape[1]))
        )
    else:
        mfcc = mfcc[:, :max_length]

    return mfcc.T


# Load dataset
X = []
y = []

for filename in os.listdir(DATASET_PATH):
    if filename.endswith(".wav"):
        digit = int(filename.split("_")[0])
        file_path = os.path.join(DATASET_PATH, filename)

        features = extract_mfcc(file_path)
        X.append(features)
        y.append(digit)

X = np.array(X)
y = np.array(y)

# Normalize features
X = (X - X.mean()) / (X.std() + 1e-8)

print("Dataset loaded successfully!")
print("Input shape:", X.shape)
print("Labels shape:", y.shape)
print("Number of recordings:", len(X))
print("Number of classes:", len(np.unique(y)))


# ==========================================
# 2. NUMPY RNN WITH BACKPROPAGATION THROUGH TIME
# ==========================================

print("\nImplementing NumPy RNN...")

# Reproducibility
np.random.seed(42)

# Train-test split
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_idx = indices[:split]
test_idx = indices[split:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# RNN dimensions
INPUT_SIZE = 13
HIDDEN_SIZE = 32
OUTPUT_SIZE = 10

# Initialize parameters
Wx = np.random.randn(INPUT_SIZE, HIDDEN_SIZE) * 0.1
Wh = np.random.randn(HIDDEN_SIZE, HIDDEN_SIZE) * 0.1
bh = np.zeros((1, HIDDEN_SIZE))

Wy = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE) * 0.1
by = np.zeros((1, OUTPUT_SIZE))


# ==========================================
# 3. FORWARD PROPAGATION
# ==========================================

def softmax(logits):
    exp_values = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def forward(X_batch):

    batch_size, time_steps, _ = X_batch.shape

    h = np.zeros((batch_size, HIDDEN_SIZE))
    states = [h]

    for t in range(time_steps):

        h = np.tanh(
            X_batch[:, t, :] @ Wx +
            h @ Wh +
            bh
        )

        states.append(h)

    logits = h @ Wy + by

    probabilities = softmax(logits)

    return probabilities, states


# ==========================================
# 4. LOSS FUNCTION
# ==========================================

def calculate_loss(probabilities, labels):

    batch_size = len(labels)

    correct_probabilities = probabilities[
        np.arange(batch_size), labels
    ]

    return -np.mean(np.log(correct_probabilities + 1e-9))


# ==========================================
# 5. BACKPROPAGATION THROUGH TIME
# ==========================================

def backward(X_batch, labels, probabilities, states):

    batch_size, time_steps, _ = X_batch.shape

    dWx = np.zeros_like(Wx)
    dWh = np.zeros_like(Wh)
    dbh = np.zeros_like(bh)

    dWy = np.zeros_like(Wy)
    dby = np.zeros_like(by)

    # Gradient of softmax and cross-entropy
    dlogits = probabilities.copy()

    dlogits[np.arange(batch_size), labels] -= 1

    dlogits /= batch_size

    # Output layer gradients
    dWy = states[-1].T @ dlogits
    dby = np.sum(dlogits, axis=0, keepdims=True)

    dh = dlogits @ Wy.T

    # Backpropagation through time
    for t in reversed(range(time_steps)):

        current_state = states[t + 1]
        previous_state = states[t]

        dtanh = dh * (1 - current_state ** 2)

        dWx += X_batch[:, t, :].T @ dtanh

        dWh += previous_state.T @ dtanh

        dbh += np.sum(dtanh, axis=0, keepdims=True)

        dh = dtanh @ Wh.T

    gradients = {
        "Wx": dWx,
        "Wh": dWh,
        "bh": dbh,
        "Wy": dWy,
        "by": dby
    }

    return gradients


# ==========================================
# 6. NUMERICAL GRADIENT VERIFICATION
# ==========================================

print("\nChecking gradients numerically...")

sample_X = X_train[:1]
sample_y = y_train[:1]

probabilities, states = forward(sample_X)

gradients = backward(
    sample_X, sample_y, probabilities, states
)


def numerical_gradient(parameter, index):

    original_value = parameter[index]
    epsilon = 1e-5

    parameter[index] = original_value + epsilon
    p1, _ = forward(sample_X)
    loss1 = calculate_loss(p1, sample_y)

    parameter[index] = original_value - epsilon
    p2, _ = forward(sample_X)
    loss2 = calculate_loss(p2, sample_y)

    parameter[index] = original_value

    return (loss1 - loss2) / (2 * epsilon)


for name, parameter in [
    ("Wx", Wx),
    ("Wh", Wh),
    ("Wy", Wy)
]:

    analytical = gradients[name][0, 0]

    numerical = numerical_gradient(parameter, (0, 0))

    difference = abs(analytical - numerical)

    print(
        f"{name}: Analytical={analytical:.8f}, "
        f"Numerical={numerical:.8f}, "
        f"Difference={difference:.8e}"
    )


# ==========================================
# 7. TRAIN THE RNN
# ==========================================

print("\nTraining NumPy RNN...")

LEARNING_RATE = 0.01
EPOCHS = 20
BATCH_SIZE = 64

for epoch in range(EPOCHS):

    shuffled_indices = np.random.permutation(len(X_train))

    total_loss = 0

    for start in range(0, len(X_train), BATCH_SIZE):

        batch_indices = shuffled_indices[start:start + BATCH_SIZE]

        batch_X = X_train[batch_indices]
        batch_y = y_train[batch_indices]

        # Forward pass
        probabilities, states = forward(batch_X)

        loss = calculate_loss(probabilities, batch_y)

        total_loss += loss

        # Backward pass
        gradients = backward(
            batch_X, batch_y, probabilities, states
        )

        # Update parameters
        Wx[:] -= LEARNING_RATE * gradients["Wx"]
        Wh[:] -= LEARNING_RATE * gradients["Wh"]
        bh[:] -= LEARNING_RATE * gradients["bh"]

        Wy[:] -= LEARNING_RATE * gradients["Wy"]
        by[:] -= LEARNING_RATE * gradients["by"]

    average_loss = total_loss / (
        len(X_train) // BATCH_SIZE + 1
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS}, "
        f"Loss: {average_loss:.4f}"
    )


# ==========================================
# 8. EVALUATE SPOKEN DIGIT CLASSIFICATION
# ==========================================

print("\nEvaluating RNN...")

probabilities, states = forward(X_test)

predictions = np.argmax(probabilities, axis=1)

accuracy = np.mean(predictions == y_test) * 100

print("Test Accuracy:", round(accuracy, 2), "%")


# ==========================================
# 9. VISUALIZE HIDDEN STATE EVOLUTION
# ==========================================

print("\nVisualizing hidden states...")

sample = X_test[:1]

_, hidden_states = forward(sample)

hidden_matrix = np.array([
    state[0] for state in hidden_states[1:]
])

plt.figure(figsize=(12, 6))

plt.imshow(
    hidden_matrix.T,
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(label="Hidden State Activation")

plt.xlabel("Time Steps")
plt.ylabel("Hidden Neurons")

plt.title("RNN Hidden State Evolution")

plt.tight_layout()

plt.savefig("rnn_hidden_states.png")

print("Hidden state visualization saved!")


# ==========================================
# 10. FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Number of classes:", OUTPUT_SIZE)
print("Hidden layer size:", HIDDEN_SIZE)
print("Test Accuracy:", round(accuracy, 2), "%")

print("\nProgram 7 completed successfully!")
