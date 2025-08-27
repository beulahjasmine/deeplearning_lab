import torch
import torch.nn as nn
import torch.nn.functional as F

# Set manual seed for reproducibility
torch.manual_seed(0)

# Simulated data
X = torch.randn(5, 4)       # 5 samples, 4 features
y = torch.tensor([0, 1, 0, 1, 0])  # Binary targets
y_onehot = F.one_hot(y, num_classes=2).float()

# Model parameters: 4→2→2
# Layer 1: Input(4) → Hidden(2)
W1 = torch.randn(4, 2, requires_grad=True)
b1 = torch.randn(2, requires_grad=True)

# Layer 2: Hidden(2) → Output(2)
W2 = torch.randn(2, 2, requires_grad=True)
b2 = torch.randn(2, requires_grad=True)

# Hyperparameters
lr = 0.01
epochs = 20

for epoch in range(epochs):
    # Forward Pass
    z1 = X @ W1 + b1        # (5x4)(4x2) + (2,) → (5x2)
    a1 = torch.relu(z1)     # Activation
    z2 = a1 @ W2 + b2       # (5x2)(2x2) + (2,) → (5x2)
    out = F.softmax(z2, dim=1)

    # Loss (Cross-Entropy with softmax)
    loss = -(y_onehot * torch.log(out)).sum(dim=1).mean()

    # Backward Pass
    loss.backward()

    # Manual Gradient Descent Update
    with torch.no_grad():
        W1 -= lr * W1.grad
        b1 -= lr * b1.grad
        W2 -= lr * W2.grad
        b2 -= lr * b2.grad

        # Zero gradients
        W1.grad.zero_()
        b1.grad.zero_()
        W2.grad.zero_()
        b2.grad.zero_()

    print(f"Epoch {epoch+1:02d} | Loss: {loss.item():.4f}")