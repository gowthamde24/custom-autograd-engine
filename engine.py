class Value:
    """ 
    Stores a single scalar value and its gradient. 
    Think of this class as a "Tracker". Instead of just holding a number (like x = 5),
    it holds the number, its slope (gradient), and remembers exactly how it was created.
    """

    def __init__(self, data, _children=(), _op=''):
        self.data = data # The actual number (e.g., 5.0)
        self.grad = 0.0  # The slope (gradient). Starts at 0. This is the "blindfolded hiker's" step size.
        
        # internal variables used for autograd graph construction
        self._backward = lambda: None # A placeholder function. It will later store the specific Chain Rule math.
        self._prev = set(_children)   # Remembers the "parents" of this number. (e.g., if c = a + b, 'a' and 'b' are children of 'c')
        self._op = _op                # Remembers the math operation used (e.g., '+', '*') for debugging.

    def __add__(self, other):
        # If 'other' is just a normal number (like 3), wrap it in our Value class so we can track it.
        other = other if isinstance(other, Value) else Value(other)
        
        # Calculate the actual math (self.data + other.data) and record how it was made.
        out = Value(self.data + other.data, (self, other), '+')

        # Define HOW to calculate the slope backwards for addition.
        def _backward():
            # In calculus, the derivative of (x + y) is exactly 1. 
            # So, we just pass the incoming gradient (out.grad) directly back to the parents.
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
            
        # Attach this specific chain rule logic to the output node.
        out._backward = _backward

        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            # In calculus, the derivative of (x * y) with respect to x is y (and vice versa).
            # So, the slope of 'self' is multiplied by 'other.data', and the slope of 'other' is multiplied by 'self.data'.
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            # The Power Rule from calculus: derivative of x^n is (n * x^(n-1)).
            # We multiply that by the incoming gradient (out.grad).
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        # The "Straight Line Bender". 
        # If the number is negative, make it 0. Otherwise, leave it as is.
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            # The slope of ReLU is 0 if the output is 0.
            # The slope is 1 if the output is positive (out.data > 0).
            # (out.data > 0) resolves to a boolean (True/False) which Python treats as 1 or 0.
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def backward(self):
        """
        This is the "Magic Button" that triggers the learning.
        Before we can calculate the slopes, we have to order all the nodes from right-to-left.
        We can't calculate a parent's slope until we know the child's slope.
        """
        # 1. Topological order all of the children in the graph
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child) # Recursively find all parents
                topo.append(v)
        build_topo(self)

        # 2. Go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1.0 # Set the final node's slope to 1 to start the chain reaction.
        
        # Loop through the nodes in reverse order (right-to-left) and trigger their stored math equations.
        for v in reversed(topo):
            v._backward()

    # --- MAGIC METHODS ---
    # These just allow us to use standard Python math symbols (+, -, *, /) 
    # even when a normal integer is on the left side of the equation.
    
    def __neg__(self): # Handles: -a
        return self * -1

    def __radd__(self, other): # Handles: 3 + a
        return self + other

    def __sub__(self, other): # Handles: a - b
        return self + (-other)

    def __rsub__(self, other): # Handles: 3 - a
        return other + (-self)

    def __rmul__(self, other): # Handles: 3 * a
        return self * other

    def __truediv__(self, other): # Handles: a / b
        return self * other**-1

    def __rtruediv__(self, other): # Handles: 3 / a
        return other * self**-1

    def __repr__(self):
        # This determines what prints out to the terminal when we print(a)
        return f"Value(data={self.data}, grad={self.grad})"