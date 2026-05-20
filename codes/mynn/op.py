from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        # He initialization stabilizes ReLU training.
        self.W = initialize_method(size=(in_dim, out_dim)) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros((1, out_dim), dtype=self.W.dtype)
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        return np.matmul(X, self.params['W']) + self.params['b']

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        assert self.input is not None, "Call forward before backward."
        self.grads['W'] = np.matmul(self.input.T, grad)
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)
        return np.matmul(grad, self.params['W'].T)
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size * kernel_size
        self.W = initialize_method(size=(out_channels, in_channels, kernel_size, kernel_size)) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros((out_channels,), dtype=self.W.dtype)
        self.grads = {'W': None, 'b': None}
        self.params = {'W': self.W, 'b': self.b}
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        self.input = None
        self.output_shape = None

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        self.input = X
        batch, _, h, w = X.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding

        padded = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')
        out_h = (h + 2 * p - k) // s + 1
        out_w = (w + 2 * p - k) // s + 1

        out = np.zeros((batch, self.out_channels, out_h, out_w), dtype=X.dtype)
        for n in range(batch):
            for oc in range(self.out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        hs = i * s
                        ws = j * s
                        region = padded[n, :, hs:hs + k, ws:ws + k]
                        out[n, oc, i, j] = np.sum(region * self.params['W'][oc]) + self.params['b'][oc]
        self.output_shape = out.shape
        return out

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        assert self.input is not None, "Call forward before backward."
        X = self.input
        batch, _, h, w = X.shape
        k = self.kernel_size
        s = self.stride
        p = self.padding

        padded = np.pad(X, ((0, 0), (0, 0), (p, p), (p, p)), mode='constant')
        d_padded = np.zeros_like(padded)
        dW = np.zeros_like(self.params['W'])
        db = np.zeros_like(self.params['b'])

        out_h = grads.shape[2]
        out_w = grads.shape[3]
        for n in range(batch):
            for oc in range(self.out_channels):
                for i in range(out_h):
                    for j in range(out_w):
                        hs = i * s
                        ws = j * s
                        g = grads[n, oc, i, j]
                        region = padded[n, :, hs:hs + k, ws:ws + k]
                        dW[oc] += g * region
                        db[oc] += g
                        d_padded[n, :, hs:hs + k, ws:ws + k] += g * self.params['W'][oc]

        self.grads['W'] = dW
        self.grads['b'] = db

        if p == 0:
            return d_padded
        return d_padded[:, :, p:-p, p:-p]
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.has_softmax = True
        self.labels = None
        self.probs = None
        self.grads = None
        self.optimizable = False

    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        assert predicts.shape[0] == labels.shape[0]
        self.labels = labels.astype(np.int64)
        if self.has_softmax:
            self.probs = softmax(predicts)
            used_preds = self.probs
        else:
            used_preds = predicts
            self.probs = predicts

        eps = 1e-12
        chosen = used_preds[np.arange(used_preds.shape[0]), self.labels]
        loss = -np.log(chosen + eps).mean()
        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        batch_size = self.probs.shape[0]
        self.grads = self.probs.copy()
        self.grads[np.arange(batch_size), self.labels] -= 1
        self.grads /= batch_size
        # Then send the grads to model for back propagation
        self.model.backward(self.grads)

    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition