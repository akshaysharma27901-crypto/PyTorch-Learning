# import torch
# x = torch.tensor([1, 2, 2, 4])
# print(x)

# import torch
# x = torch.tensor([2, 3, 4])
# y = torch.tensor([2, 5, 6])
# w = x+y
# print("Tensor Sum is:", w)

# import torch
# scalar = torch.tensor(42)
# print(scalar.ndim)
# print(scalar.shape)

# vector = torch.tensor([42, 134, 122])
# print(vector.ndim)
# print(vector.shape)

# matrix = torch.tensor([[[2, 3, 4], [4, 6, 8], [8, 12, 16]]])
# print(matrix.ndim)
# print(matrix.shape)

# tensor = torch.tensor([[[[1,2], [3,4.5], [6,7,8,9]]]])
# print(tensor.ndim)
# print(tensor.shape)

# Autograd

# import torch
# x = torch.tensor(3.0, requires_grad=True)
# y = x**2 + 2*x
# y.backward()
# print(x.grad)

# x = torch.tensor(4.0, requires_grad=True)
# y = torch.tensor(3.0, requires_grad=True)

# w = x**2 + y**2 + 2*x*y
# w.backward()
# print(x.grad)
# print(y.grad)

# MINI PROJECT

import torch

tensor1 = torch.tensor([[[[1,7,21], [3,4,5], [6,7,8]]]])
tensor2 = torch.tensor([[[[1,2,22], [32,14,8], [5,6,18]]]])

multi = tensor1*tensor2
Min = torch.min(tensor1, tensor2)
Max = torch.max(tensor1, tensor2) 

print("Multiplaction: ", multi)
print("Minimum: ", Min)
print("Maximum: ", Max)