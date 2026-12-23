# Multiple Neural Network


# import torch
# import torch.nn as nn

# torch.manual_seed(42)

# # 1. Generate training data
# X = torch.rand(200, 3)

# # Target formula
# y = (
#     2 * X[:, 0:1]
#     + 3 * X[:, 1:2]
#     + 4 * X[:, 2:3]
# )

# # 2. Build neural network
# model = nn.Sequential(
#     nn.Linear(3, 4),
#     nn.ReLU(),
#     nn.Linear(4, 1)
# )

# # 3. Loss and optimizer
# loss_function = nn.MSELoss()
# optimizer = torch.optim.Adam(
#     model.parameters(), lr=0.03
# )

# # 4. Training
# for epoch in range(501):

#     prediction = model(X)

#     loss = loss_function(prediction, y)

#     optimizer.zero_grad()
#     loss.backward()
#     optimizer.step()

#     if epoch % 100 == 0:
#         print(f"Epoch: {epoch}, Loss: {loss.item():.6f}")

# # 5. Test the model
# test = torch.tensor([[2.0, 1.0, 2.0]])

# result = model(test)

# print("Predicted:", result.item())
# print("Actual: 20")



import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

# Dataset
X = torch.rand(1000, 3)
y = 2*X[:, 0:1] + 3*X[:, 1:2] + 4*X[:, 2:3]

dataset = TensorDataset(X, y)

# Batch size = 100
loader = DataLoader(
    dataset,
    batch_size=100,
    shuffle=True
)

# Neural network
model = nn.Sequential(
    nn.Linear(3, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

# Training
for epoch in range(20):

    total_loss = 0

    for batch_X, batch_y in loader:

        prediction = model(batch_X)
        loss = loss_fn(prediction, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}, "
        f"Loss: {total_loss/len(loader):.6f}"
    )
