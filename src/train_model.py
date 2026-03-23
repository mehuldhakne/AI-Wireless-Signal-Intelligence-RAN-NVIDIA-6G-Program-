import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# load dataset
df = pd.read_csv("data/signal_dataset.csv")

X = df.drop("label", axis=1).values
y = df["label"].values

# encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# convert to torch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)

# neural network
model = nn.Sequential(
    nn.Linear(256,64),
    nn.ReLU(),
    nn.Linear(64,2)
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# training loop
for epoch in range(50):

    outputs = model(X_train)
    loss = loss_fn(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print("Epoch:", epoch, "Loss:", loss.item())

# test accuracy
with torch.no_grad():

    preds = model(X_test)
    predicted = torch.argmax(preds, axis=1)

    accuracy = (predicted == y_test).float().mean()

print("Test Accuracy:", accuracy.item())

torch.save(model.state_dict(), "models/signal_model.pth")
print("Model saved to models/signal_model.pth")
