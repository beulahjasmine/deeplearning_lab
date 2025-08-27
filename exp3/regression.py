import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

# === Example: Load your data ===
# data = pd.read_csv('supermarket_sales.csv')

# For demo, create dummy data:
np.random.seed(42)
num_samples = 1000
# Features: 5 numerical features (e.g. price, store size, promotion)
X = np.random.rand(num_samples, 5)
# Target: sales revenue (continuous)
y = X @ np.array([10, -2, 3, 5, 1]) + 4 + np.random.randn(num_samples) * 0.5  # linear relation + noise

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)


# Define the deep neural network model
class SalesRegressionModel(nn.Module):
    def __init__(self):
        super(SalesRegressionModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 10),  # input layer to hidden
            nn.ReLU(),
            nn.Linear(10, 8),  # hidden layer
            nn.ReLU(),
            nn.Linear(8, 1)  # output layer (regression)
        )

    def forward(self, x):
        return self.layers(x)


# Instantiate model, loss function, optimizer
model = SalesRegressionModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
num_epochs = 100
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test)
            val_loss = criterion(val_outputs, y_test)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

# After training, you can use model(X_test) to predict new sales
