import torch
import torch.nn as nn
import torch.optim as optim

# Define the network architecture
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(4, 2)  # input layer to first hidden layer
        self.fc2 = nn.Linear(2, 2)  # first hidden to second hidden layer
        self.fc3 = nn.Linear(2, 1)  # second hidden layer to output

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)  # no activation for output layer (assuming regression)
        return x

# Instantiate model
model = SimpleNet()

# Define loss function
criterion = nn.MSELoss()

# Define optimizer - SGD
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Dummy data
inputs = torch.randn(10, 4)  # batch size 10, input features 4
targets = torch.randn(10, 1)  # corresponding targets

# Training step
model.train()
optimizer.zero_grad()  # clear gradients
outputs = model(inputs)  # forward pass
loss = criterion(outputs, targets)  # compute loss
loss.backward()  # backward pass: compute gradients
optimizer.step()  # SGD update step

print(f"Loss: {loss.item():.4f}")
