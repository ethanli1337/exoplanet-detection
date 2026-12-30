import torch 
import torch.nn as nn 
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from model import ExoplanetModel


from model import ExoplanetModel 
from data_loader import load_data
from inspect_data import load_astronet_data

seed = 42
torch.manual_seed(seed)

X, y = load_astronet_data("data/raw/train-00000-of-00008")

label_map ={
    "AFP" : 0,
    "NTP" : 1,
    "PC" : 2
}

y = np.array([label_map[label] for label in y])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train = torch.tensor(X_train, dtype=torch.float32) 
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32)

model = ExoplanetModel()

criterion = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(20):
    model.train()

    for inputs, labels in train_loader:
        # forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")


model.eval()

correct = 0
total = 0

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total

print(f"Test Accuracy: {accuracy:.4%}")

print("Training labels:", np.bincount(y_train.numpy()))
print("Test labels:", np.bincount(y_test.numpy()))

all_predictions = []
all_labels = []

model.eval()

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.numpy())
        all_labels.extend(labels.numpy())

print(confusion_matrix(all_labels, all_predictions))

# X, y = load_data("data/raw/exoTrain.csv")

# y = y - 1

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     random_state=42,
#     stratify=y
# )

# X_train = torch.tensor(X_train, dtype=torch.float32) 
# X_test = torch.tensor(X_test, dtype=torch.float32)

# y_train = torch.tensor(y_train, dtype=torch.long)
# y_test = torch.tensor(y_test, dtype=torch.long)

# train_dataset = TensorDataset(X_train, y_train)
# test_dataset = TensorDataset(X_test, y_test)

# train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=32)

# model = ExoplanetModel()

# criterion = torch.nn.CrossEntropyLoss()

# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# for epoch in range(20):
#     model.train()

#     for inputs, labels in train_loader:
#         # forward pass
#         outputs = model(inputs)
#         loss = criterion(outputs, labels)

#         # backprop
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#     print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")


# model.eval()

# correct = 0
# total = 0

# with torch.no_grad():
#     for inputs, labels in test_loader:
#         outputs = model(inputs)
#         predictions = outputs.argmax(dim=1)

#         correct += (predictions == labels).sum().item()
#         total += labels.size(0)

# accuracy = correct / total

# print(f"Test Accuracy: {accuracy:.4%}")

# print("Training labels:", np.bincount(y_train.numpy()))
# print("Test labels:", np.bincount(y_test.numpy()))

# all_predictions = []
# all_labels = []

# model.eval()

# with torch.no_grad():
#     for inputs, labels in test_loader:
#         outputs = model(inputs)
#         predictions = outputs.argmax(dim=1)

#         all_predictions.extend(predictions.numpy())
#         all_labels.extend(labels.numpy())

# print(confusion_matrix(all_labels, all_predictions))