import numpy as np
from autograd.main import Tensor


class Module:
    def parameters(self):
        params = [] #collect all tensr params inside this module
        for attr, value in self.__dict__.items():
            if isinstance(value, Tensor):
                params.append(value)
            elif isinstance(value, Module):
                params += value.parameters()
        return params
    
    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()
    

class Linear(Module):
    def __init__(self, in_features, out_features):
        limit = np.sqrt(6 / (in_features + out_features))
        self.W = Tensor(np.random.uniform(-limit, limit, (in_features, out_features)), requires_grad=True)
        self.b = Tensor(np.zeros(out_features), requires_grad=True)

    def __call__(self, x):
        return x @ self.W + self.b
        

class ReLU(Module):
    def __call__(self,x):
        return x.relu()

class Sigmoid(Module):
    def __call__(self,x):
        return x.sigmoid()
    

class Sequential(Module):
    def __init__(self, *layers):
        self.layers = layers
    
    def __call__(self,x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        params = []
        for layer in self.layers:
            params += layer.parameters()
        return params
    
class MSELoss:
    def __call__(self, pred, target):
        diff = pred - target
        return (diff * diff).sum() / Tensor(pred.data.size)
    

class CrossEntropyLoss: 
    def __call__(self, pred, target):
        exp_logits = pred.exp()
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        log_probs = (probs + Tensor(1e-8)).log()
        
        loss = -(target * log_probs).sum() / Tensor(pred.data.shape[0])
        return loss
    
class Optimizer:
    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()


class SGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.velocities = [np.zeros_like(p.data) for p in params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            self.velocities[i] = self.momentum * self.velocities[i] - self.lr * grad
            p.data += self.velocities[i]

