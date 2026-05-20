from .op import *
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    def __init__(self, size_list=None, act_func=None, lambda_list=None):
        self.size_list = size_list
        self.act_func = act_func

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                if act_func == 'Logistic':
                    raise NotImplementedError
                elif act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(size_list) - 2:
                    self.layers.append(layer_f)

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
        outputs = X
        for layer in self.layers:
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self):
        self.layers = [
            conv2D(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1),
            ReLU(),
            Linear(in_dim=8 * 28 * 28, out_dim=128),
            ReLU(),
            Linear(in_dim=128, out_dim=10)
        ]
        self._flatten_input_shapes = {}

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        outputs = X
        self._flatten_input_shapes = {}
        if outputs.ndim == 2:
            side = int((outputs.shape[1]) ** 0.5)
            outputs = outputs.reshape(outputs.shape[0], 1, side, side)

        for idx, layer in enumerate(self.layers):
            if isinstance(layer, Linear) and outputs.ndim > 2:
                self._flatten_input_shapes[idx] = outputs.shape
                outputs = outputs.reshape(outputs.shape[0], -1)
            outputs = layer(outputs)
        return outputs

    def backward(self, loss_grad):
        grads = loss_grad
        for idx in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[idx]
            grads = layer.backward(grads)
            if idx in self._flatten_input_shapes:
                grads = grads.reshape(self._flatten_input_shapes[idx])
        return grads
    
    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            payload = pickle.load(f)

        arch = payload['arch']
        params = payload['params']
        self.layers = []
        p_idx = 0
        for item in arch:
            if item['type'] == 'conv2D':
                layer = conv2D(
                    in_channels=item['in_channels'],
                    out_channels=item['out_channels'],
                    kernel_size=item['kernel_size'],
                    stride=item['stride'],
                    padding=item['padding']
                )
                layer.params['W'] = params[p_idx]['W']
                layer.params['b'] = params[p_idx]['b']
                layer.weight_decay = params[p_idx]['weight_decay']
                layer.weight_decay_lambda = params[p_idx]['lambda']
                p_idx += 1
            elif item['type'] == 'Linear':
                layer = Linear(in_dim=item['in_dim'], out_dim=item['out_dim'])
                layer.params['W'] = params[p_idx]['W']
                layer.params['b'] = params[p_idx]['b']
                layer.weight_decay = params[p_idx]['weight_decay']
                layer.weight_decay_lambda = params[p_idx]['lambda']
                p_idx += 1
            elif item['type'] == 'ReLU':
                layer = ReLU()
            else:
                raise ValueError(f"Unknown layer type: {item['type']}")
            self.layers.append(layer)
        
    def save_model(self, save_path):
        arch = []
        params = []
        for layer in self.layers:
            if isinstance(layer, conv2D):
                arch.append({
                    'type': 'conv2D',
                    'in_channels': layer.in_channels,
                    'out_channels': layer.out_channels,
                    'kernel_size': layer.kernel_size,
                    'stride': layer.stride,
                    'padding': layer.padding
                })
            elif isinstance(layer, Linear):
                arch.append({
                    'type': 'Linear',
                    'in_dim': layer.params['W'].shape[0],
                    'out_dim': layer.params['W'].shape[1]
                })
            elif isinstance(layer, ReLU):
                arch.append({'type': 'ReLU'})

            if layer.optimizable:
                params.append({
                    'W': layer.params['W'],
                    'b': layer.params['b'],
                    'weight_decay': layer.weight_decay,
                    'lambda': layer.weight_decay_lambda
                })

        with open(save_path, 'wb') as f:
            pickle.dump({'arch': arch, 'params': params}, f)