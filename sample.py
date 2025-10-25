import numpy as np

def step_function(x):
    return 1 if x >= 0 else 0

class perceptron:
    def __init__(self, learning_rate = 0.1, epochs = 10):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def train(self, X, y):
        num_samples, num_features = X.shape
        self.weights = np.zeros(num_features)
        self.bias = 0

        for _ in range(self.epochs):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i , self.weights) + self.bias
                y_pred = step_function(linear_output)
                error = y[idx] - y_pred

                self.weights += self.lr * error * x_i
                self.bias += self.lr * error

    def predict(self , X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.array([step_function(x) for x in linear_output])

X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1])

model = perceptron(learning_rate=0.1 , epochs=10)
model.train(X,y)

predictions = model.predict(X)
print("Predicted output: " , predictions)
print("Expected output: " , y)
