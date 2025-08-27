import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

class LogisticRegressionModel:
    def init(self, X):
        self.weights = torch.rand(X.shape[1], 1, dtype=torch.float64, requires_grad=True)3
        self.bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    def forward(self, X):
        return torch.matmul(X, self.weights) + self.bias

    def loss_function(self, y_pred, y_true):
        return nn.BCEWithLogitsLoss()(y_pred, y_true)

# dataset
X, y = make_classification(n_samples=100, n_features=4, n_classes=2, random_state=42)
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train = torch.tensor(X_train, dtype=torch.float64)
y_train = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float64)
X_test = torch.tensor(X_test, dtype=torch.float64)
y_test = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float64)

model = LogisticRegressionModel(X_train)
outputs = model.forward(X_train)
loss = model.loss_function(outputs, y_train)

print("Loss:", loss.item())