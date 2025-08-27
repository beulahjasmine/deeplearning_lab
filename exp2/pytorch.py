import torch, torch.nn as nn, torch.optim as optim

# Dummy data (100 samples, 5 features)
X = torch.randn(100, 5)
y = (torch.rand(100) > 0.5).float().unsqueeze(1)

# Simple MLP
model = nn.Sequential(
    nn.Linear(5, 4), nn.ReLU(),
    nn.Linear(4, 1)
)

print("Weights BEFORE training:", model[0].weight.data)

# Train
opt = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.BCEWithLogitsLoss()
for _ in range(10):
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    opt.step()

print("Weights AFTER training:", model[0].weight.data)
