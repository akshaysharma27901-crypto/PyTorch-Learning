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