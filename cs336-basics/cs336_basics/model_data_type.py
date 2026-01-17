import torch
from torch import nn
class ToyModel(nn.Module): 
    def __init__(self, in_features: int, out_features: int): 
        super().__init__() 
        self.fc1 = nn.Linear(in_features, 10, bias=False) 
        self.ln = nn.LayerNorm(10) 
        self.fc2 = nn.Linear(10, out_features, bias=False) 
        self.relu = nn.ReLU()  
    def forward(self, x): 
        print("forward1",x.dtype)
        x = self.relu(self.fc1(x)) 
        print("forward2",x.dtype)
        x = self.ln(x) 
        x = self.fc2(x) 
        return x

model = ToyModel(32,1)
print(model.fc1.weight.dtype)
print(model.ln.weight.dtype)
print(model.fc2.weight.dtype)
x = torch.randn(1,32)
print(x.dtype)
y = model(x)
loss = (y - 1)**2
loss.backward()
print(loss.dtype)
print(model.fc1.weight.grad.dtype)
print("auto cast")
with torch.autocast(device_type="cpu",dtype=torch.bfloat16):
    model = ToyModel(32,1)
    x = torch.randn(1,32)
    print(x.dtype)
    y = model(x)
    print(model.fc1.weight.dtype)
    print(model.ln.weight.dtype)
    print(model.fc2.weight.dtype)
    loss = (y - 1)**2
    loss.backward()
    print(loss.dtype)
    print(model.fc1.weight.grad.dtype)