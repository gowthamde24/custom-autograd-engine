from engine import Value
from nn import MLP

# 1. Initialize our Neural Network
# It takes 3 inputs, has two hidden layers of 4 neurons each, and 1 output neuron.
n = MLP(3, [4, 4, 1])

# 2. Create a tiny dataset
# 4 examples. Each example has 3 features.
xs = [
  [2.0, 3.0, -1.0],
  [3.0, -1.0, 0.5],
  [0.5, 1.0, 1.0],
  [1.0, 1.0, -1.0],
]
# The desired answers for the 4 examples (Binary classification: 1.0 or -1.0)
ys = [1.0, -1.0, -1.0, 1.0]

print("Starting Training Loop...\n")

# 3. THE TRAINING LOOP (The hiker walking down the mountain)
for k in range(20): # We will take 20 steps down the mountain
    
    # --- FORWARD PASS ---
    # The network guesses the answers based on its current random weights
    ypred = [n(x) for x in xs]
    
    # Calculate the "Loss" (How wrong is the network?)
    # We use Mean Squared Error (MSE): (prediction - actual)^2
    loss = sum((yout - ygt)**2 for yout, ygt in zip(ypred, ys))
    
    # --- BACKWARD PASS ---
    # Reset all gradients to zero before we calculate the new slopes
    for p in n.parameters():
        p.grad = 0.0
        
    # Calculate the exact slope (gradient) for every single weight
    loss.backward()
    
    # --- GRADIENT DESCENT (The Step) ---
    # Update the weights. We move in the OPPOSITE direction of the gradient.
    # 0.05 is the "learning rate" (how big of a step the hiker takes)
    for p in n.parameters():
        p.data += -0.05 * p.grad
        
    # Print the loss at this step. We want to see this number drop to near 0!
    print(f"Step {k}: Loss = {loss.data:.4f}")

print("\nFinal Predictions after training:")
print([y.data for y in ypred])