import torch

x = torch.tensor([5.0])
w = torch.tensor([3.0])
b = torch.tensor([2.0])

y = x * w + b
print(y)

# Neural Network

import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(3, 4),
    nn.ReLU(),
    nn.Linear(4, 1)
)

x = torch.tensor([[2000.0, 2.0, 5.0]])

output = model(x)

print("Prediction: ", output)
print("Output shape: ", output.shape)

import torch
import torch.nn as nn

# Create training data
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[2.0], [4.0], [6.0], [8.0]])

model = nn.Linear(1, 1)

loss_function = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(), lr=0.01
)

for epoch in range(100):

    prediction = model(X)

    loss = loss_function(prediction, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:
        print(epoch, loss.item())

        test = torch.tensor([[10.0]])

result = model(test)

print(result.item())
