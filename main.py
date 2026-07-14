import help
import torch
import torch.nn as nn
import torch.optim as optim
distance= torch.tensor([[4.0],[7.0],[9.0],[14.0],[22.0]], dtype=torch.float32)
time=torch.tensor([[4.0],[9.0],[14.0],[18.0],[25.0]], dtype=torch.float32)
model= nn.Sequential(nn.Linear(1,1))
loss_function=nn.MSELoss()
optimizer=optim.SGD(model.parameters(),lr=0.0001)
for epoch in range(500):
    # Reset the optimizer's gradients
    optimizer.zero_grad()
    # Make predictions (forward pass)
    outputs = model(distance)
    # Calculate the loss
    loss = loss_function(outputs, time)
    # Calculate adjustments (backward pass)
    loss.backward()
    # Update the model's parameters
    optimizer.step()
    # Print loss every 50 epochs
    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1}: Loss = {loss.item()}")
help.plot_results(model,distance,time)
layer=model[0]
w=layer.weight.data.numpy()
b=layer.bias.data.numpy()
print(f"weight:{w}")
print(f"bias:{b}")
new_distance=torch.tensor([[40]],dtype=torch.float32)
model.eval()
with torch.no_grad():
    prediction=model(new_distance)
if prediction>100:
    print(f" ok , you can go{prediction}")
else:
    print(f"No {prediction.item()}")