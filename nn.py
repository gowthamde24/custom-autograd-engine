import random
from engine import Value

class Module:
    """
    The "Base Template".
    In object-oriented programming, this is a parent class. Neuron, Layer, and MLP
    will all inherit from this, meaning they all automatically get these functions.
    """

    def zero_grad(self):
        # The "Memory Wipe". 
        # In PyTorch, gradients ACCUMULATE (they add up over time). 
        # Before our blindfolded hiker takes a NEW step down the mountain, 
        # we have to wipe their memory of the old slope so they don't get confused.
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        # A placeholder function. The child classes will overwrite this to return 
        # a list of all their specific weights and biases.
        return []

class Neuron(Module):
    """
    The "Single Brain Cell".
    It takes multiple inputs, multiplies each by a weight, adds a single bias, 
    and passes the result through an activation function (ReLU).
    """

    def __init__(self, nin, nonlin=True):
        # nin = "Number of Inputs" coming into this neuron.
        # w = "Weights" (The dials). We create one random weight (between -1 and 1) for every input.
        # These weights are the actual things the AI is "learning" (adjusting).
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        
        # b = "Bias" (The trigger). This shifts the output left or right. 
        # It determines how "trigger happy" this specific neuron is. Starts at 0.
        self.b = Value(0)
        
        # nonlin = A boolean (True/False) to decide if we bend the line using ReLU.
        self.nonlin = nonlin

    def __call__(self, x):
        # THE FORWARD PASS (The Guess)
        # 1. zip(self.w, x) pairs up each weight with its corresponding input.
        # 2. wi*xi multiplies them together.
        # 3. sum(..., self.b) adds all those multiplications together, and then adds the bias at the end.
        # This is exactly the formula for a straight line: y = (w * x) + b
        act = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)
        
        # If nonlin is True, bend the straight line using ReLU so it can learn complex shapes.
        # If False, just return the straight line (usually only done for the very final output node).
        return act.relu() if self.nonlin else act

    def parameters(self):
        # Returns a flat list of every single adjustable dial inside this neuron (all weights + the bias).
        return self.w + [self.b]

    def __repr__(self):
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"

class Layer(Module):
    """
    A "Row of Brain Cells".
    A layer is literally just a list of Neurons sitting side-by-side.
    """

    def __init__(self, nin, nout, **kwargs):
        # nout = "Number of Outputs" (which equals the number of neurons we want in this layer).
        # We use a list comprehension to create 'nout' number of Neurons.
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        # When data (x) comes into this layer, we feed it to every single neuron in the list.
        # 'out' becomes a list of their individual answers.
        out = [n(x) for n in self.neurons]
        
        # If there's only one neuron (like in the final output layer), just return the single answer.
        # Otherwise, return the whole list of answers.
        return out[0] if len(out) == 1 else out

    def parameters(self):
        # Goes through every neuron in the layer, asks for its parameters (weights/biases),
        # and combines them all into one giant list.
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"

class MLP(Module):
    """
    The "Full Brain" (Multi-Layer Perceptron).
    This strings multiple Layers together in a sequence.
    """

    def __init__(self, nin, nouts):
        # nin = Number of inputs into the whole network.
        # nouts = A list defining the size of all the hidden layers and the final output layer.
        # Example: MLP(3, [4, 4, 1]) -> 3 inputs, two hidden layers of 4, one output layer of 1.
        
        # sz combines the input size and output sizes into one master list of sizes: [3, 4, 4, 1]
        sz = [nin] + nouts
        
        # Creates a list of Layers. 
        # Notice `nonlin=i!=len(nouts)-1`: This ensures every layer gets a ReLU bender EXCEPT the very last layer.
        # We want the final prediction to be raw, unbounded numbers.
        self.layers = [Layer(sz[i], sz[i+1], nonlin=i!=len(nouts)-1) for i in range(len(nouts))]

    def __call__(self, x):
        # The data 'x' acts like a baton in a relay race.
        # It goes into the first layer, the output becomes the new 'x', 
        # which goes into the second layer, and so on until the end.
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        # The ultimate collector. It goes through every layer, grabs every parameter 
        # from every neuron, and puts them in one massive list. 
        # In our train.py file, this is the exact list we loop through to update the weights!
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"