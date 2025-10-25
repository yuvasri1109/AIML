import numpy as np
 
X = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 1],  [1, 1, 1], [0.5, 0.5, 0.5]])
y = np.array([[0], [0], [1], [1], [1]])

input_neurons = 3
hidden_neurons = 2
output_neurons = 1

W1 = np.random.rand(input_neurons, hidden_neurons)
b1 = np.random.rand(1, hidden_neurons)
W2 = np.random.rand(hidden_neurons, output_neurons)
b2 = np.random.rand(1, output_neurons)

learning_rate = 0.1
epochs = 10000  

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
 
def sigmoid_derivative(x):
    return x * (1 - x)

for epoch in range(epochs):
    hidden_input = np.dot(X, W1) + b1
    hidden_output = sigmoid(hidden_input)
 
    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)

    error = y - final_output

    d_output = error * sigmoid_derivative(final_output)
    d_hidden = d_output.dot(W2.T) * sigmoid_derivative(hidden_output)

    W2 += hidden_output.T.dot(d_output) * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    W1 += X.T.dot(d_hidden) * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate

print("\n--- Testing the Trained MLP for XOR Gate ---")
for i in range(len(X)):
    hidden_layer = sigmoid(np.dot(X[i], W1) + b1)
    output_layer = sigmoid(np.dot(hidden_layer, W2) + b2)
    prediction = round(float(output_layer))
    result = 1 if prediction == 1 else 0
    print(f"Input: {X[i]} --> Result: {result}")