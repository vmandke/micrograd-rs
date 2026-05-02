use crate::engine::Value;
use rand::Rng;

pub struct Neuron {
    pub weights: Vec<Value>,
    pub bias: Value,
}

impl Neuron {
    pub fn new(num_inputs: usize) -> Self {
        let mut rng = rand::thread_rng();
        let weights = (0..num_inputs)
            .map(|_| Value::new(rng.gen_range(-1.0..1.0)))
            .collect();
        let bias = Value::new(rng.gen_range(-1.0..1.0));
        Neuron { weights, bias }
    }

    // Note: using forward instead of call operator as in Python;
    // I am still not sure how to implement call operator in Rust;
    pub fn forward(&self, inputs: &[Value]) -> Value {
        // Compute the weighted sum of inputs and bias
        let sum = self
            .weights
            .iter()
            .zip(inputs)
            .fold(self.bias.clone(), |acc, (w, x)| {
                let wx = w * x;
                &acc + &wx
            });
        // Apply the activation function (tanh)
        sum.tanh()
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut params = self.weights.clone();
        params.push(self.bias.clone());
        params
    }
}

pub struct Layer {
    pub neurons: Vec<Neuron>,
}

impl Layer {
    pub fn new(num_inputs: usize, num_neurons: usize) -> Self {
        // Builds a layer of fully connected neurons;
        // each neuron takes num_inputs weights; And this layer has num_neurons neurons
        let neurons = (0..num_neurons).map(|_| Neuron::new(num_inputs)).collect();
        Layer { neurons }
    }

    pub fn forward(&self, inputs: &[Value]) -> Vec<Value> {
        // Forward the inputs through each neuron in the layer and collect the outputs
        // As there are num_neurons in this layer, we will get num_neurons outputs;
        // Each output is the result of forward pass through a neuron
        self.neurons
            .iter()
            .map(|neuron| neuron.forward(inputs))
            .collect()
    }
    pub fn parameters(&self) -> Vec<Value> {
        self.neurons.iter().flat_map(|n| n.parameters()).collect()
    }
}

pub struct MLP {
    pub layers: Vec<Layer>,
}

impl MLP {
    pub fn new(num_inputs: usize, layer_sizes: &[usize]) -> Self {
        // Builds a multi-layer perceptron (MLP) with the specified architecture
        // num_inputs is the number of input features; layer_sizes is a list of number of neurons in each layer
        let mut layers = Vec::new();
        let mut current_inputs = num_inputs;
        for &size in layer_sizes {
            layers.push(Layer::new(current_inputs, size));
            // The size of current layer will be the input to the next layer
            current_inputs = size;
        }
        MLP { layers }
    }

    pub fn forward(&self, inputs: &[Value]) -> Vec<Value> {
        // Forward the inputs through each layer in the MLP and collect the final outputs
        let mut current_outputs = inputs.to_vec();
        for layer in &self.layers {
            current_outputs = layer.forward(&current_outputs);
        }
        current_outputs
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }

    pub fn step(&self, lr: f64) {
        for p in self.parameters() {
            let grad = p.0.borrow().grad;
            p.0.borrow_mut().data -= lr * grad;
        }
    }

    pub fn reset_grad(&self) {
        for p in self.parameters() {
            p.0.borrow_mut().grad = 0.0;
        }
    }
}
