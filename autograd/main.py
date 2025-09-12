import numpy as np

class Tensor: 
    def __init__(self, data, requires_grad=False):
        self.data = np.array(data, dtype=float)
        self.requires_grad = requires_grad
        self.grad = None    #will be filled during backprop
        self.grad_fn = None
        self.parents = []

    def backward(self, grad_output=None):
        if grad_output is None:
            grad_output = np.ones_like(self.data)

        topo_order = topological_sort(self)
        self.grad = grad_output

        for t in reversed(topo_order):
            if t.grad_fn is not None:
                grads_to_parents = t.grad_fn.backward(t.grad, t.parents)
                for parent, grad in zip(t.parents, grads_to_parents):
                    if parent.requires_grad:
                        grad = unbroadcast(grad, parent.data.shape)
                        if parent.grad is None:
                            parent.grad = grad
                        else:
                            parent.grad += grad

    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad})"
    
    def zero_grad(self):
        self.grad = None

    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return AddFuntion().forward(self, other)

    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return MulFunction().forward(self, other)

    def __sub__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return SubFunction().forward(self, other)

    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return DivFunction().forward(self, other)
    
    def __pow__(self, n):
        return PowFunction(n).forward(self)

    def exp(self): 
        return ExpFunction().forward(self)
        
    def log(self):
        return LogFunction().forward(self)

    def matmul(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return MatMulFunction().forward(self, other)
    
    def sum(self, axis=None, keepdims=False):
        return SumFunction(axis, keepdims).forward(self)
    
    def relu(self):
        return ReLUFunction().forward(self)
    
    def sigmoid(self):
        return SigmoidFunction().forward(self) 

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self.matmul(other)
    def __neg__(self):
        return self * Tensor(-1.0)


#math
class AddFuntion:
    def forward(self, x, y):
        out = Tensor(x.data + y.data, requires_grad=(x.requires_grad or y.requires_grad))
        out.parents = [x,y]
        out.grad_fn = self
        return out
    
    def backward(self, grad_output, parents):
        return grad_output, grad_output


class MulFunction:
    def forward(self, x, y):
        out = Tensor(x.data * y.data, requires_grad=(x.requires_grad or y.requires_grad))
        out.parents = [x,y]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, y = parents
        dx = grad_output * y.data
        dy = grad_output * x.data
        return unbroadcast(dx, x.data.shape), unbroadcast(dy, y.data.shape)


class SubFunction:
    def forward(self, x, y):
        out = Tensor(x.data - y.data, requires_grad=(x.requires_grad or y.requires_grad))
        out.parents = [x, y]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        return grad_output, -grad_output


class DivFunction:
    def forward(self, x, y):
        out = Tensor(x.data / y.data, requires_grad=(x.requires_grad or y.requires_grad))
        out.parents = [x, y]
        out.grad_fn = self
        return out
    
    def backward(self, grad_output, parents):
        x, y = parents
        return grad_output * (1 / y.data), grad_output * (-x.data / (y.data ** 2))


class PowFunction:
    def __init__(self, n):
        self.n = n 

    def forward(self, x):
        out = Tensor(x.data ** self.n, requires_grad=x.requires_grad)
        out.parents = [x]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, = parents
        return grad_output * (self.n * (x.data ** (self.n - 1))),


class ExpFunction:
    def forward(self, x):
        out = Tensor(np.exp(x.data), requires_grad=x.requires_grad)
        out.parents = [x]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, = parents
        return grad_output * np.exp(x.data),


class LogFunction:
    def forward(self, x):
        out = Tensor(np.log(x.data), requires_grad=x.requires_grad)
        out.parents = [x]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, = parents
        return grad_output * (1 / x.data),


class MatMulFunction:
    def forward(self, x, y):
        out_data = np.matmul(x.data, y.data)
        out = Tensor(out_data, requires_grad=(x.requires_grad or y.requires_grad))
        out.parents = [x, y]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, y = parents
        grad_x = np.matmul(grad_output, y.data.T) if x.requires_grad else None
        grad_y = np.matmul(x.data.T, grad_output) if y.requires_grad else None
        return grad_x, grad_y


class SumFunction:
    def __init__(self, axis=None, keepdims=False):
        self.axis = axis
        self.keepdims = keepdims
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.data.shape
        out = Tensor(
            np.array(x.data.sum(axis=self.axis, keepdims=self.keepdims)),
            requires_grad=x.requires_grad
        )
        out.parents = [x]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        (x,) = parents
        grad = grad_output * np.ones_like(x.data)
        return (grad,)


class ReLUFunction:
    def forward(self, x):
        out_data = np.maximum(0, x.data)
        out = Tensor(out_data, requires_grad=x.requires_grad)
        out.parents = [x]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, = parents
        grad_x = grad_output * (x.data > 0)
        return (grad_x,)


class SigmoidFunction:
    def forward(self, x):
        out_data = 1 / (1 + np.exp(-x.data))
        out = Tensor(out_data, requires_grad=x.requires_grad)
        out.parents = [x]
        out.grad_fn = self
        return out

    def backward(self, grad_output, parents):
        x, = parents
        sig = 1 / (1 + np.exp(-x.data))
        grad_x = grad_output * sig * (1 - sig)
        return (grad_x),


#unbroadcast
def unbroadcast(grad, shape):
    while len(grad.shape) > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


#topo sort for deep graphs
def topological_sort(tensor):
    visited = set()
    order = []

    def build(t):
        if t not in visited:
            visited.add(t)
            for parent in t.parents:
                build(parent)
            order.append(t)

    build(tensor)
    return order

#can now handle reasonably complex computational graphs, need nn to next