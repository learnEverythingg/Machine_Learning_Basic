import numpy as np

class LogisticRegressionSGDModel:
    def __init__(self, learning_rate=0.1, max_iter=100, random_state=42):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.random_state = random_state
        self.w = None
        self.b = 0.0
        
        # Initialize LogLoss history
        self.LogLoss_history = []
        self.weights_history = []

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-z))

    def _logloss(self, y, p):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        num_samples, num_features = X.shape

        self.w = np.zeros(num_features)
        self.b = 0.0

        rng = np.random.RandomState(self.random_state)

        train_pred = self._sigmoid(X @ self.w + self.b)
        train_loss = self._logloss(y, train_pred)
        self.LogLoss_history.append(train_loss)
        self.weights_history.append(self.w.copy())
        
        for _ in range(self.max_iter):
            idx = rng.permutation(num_samples)
            X_shuffled = X[idx]
            y_shuffled = y[idx]

            LogLoss = 0.0
            for i in range(num_samples):
                x_i = X_shuffled[i]
                y_i = y_shuffled[i]

                z = np.dot(x_i, self.w) + self.b
                p = self._sigmoid(z)
                p = np.clip(p, 1e-15, 1 - 1e-15)

                dw = (p - y_i) * x_i
                db = (p - y_i)

                self.w -= self.learning_rate * dw
                self.b -= self.learning_rate * db
            
            train_pred = self._sigmoid(X @ self.w + self.b)
            train_loss = self._logloss(y, train_pred)
            self.LogLoss_history.append(train_loss)
         
            # Store LogLoss and weights for plotting
            self.weights_history.append(self.w.copy())

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        z = np.dot(X, self.w) + self.b
        p = self._sigmoid(z)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
    
class LogisticRegressionBGDModel:
    def __init__(self, C=1.0, learning_rate=0.01, max_iter=300):
        # Initialize model parameters
        self.C = C
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        
        # Initialize weights and bias
        self.weights = None
        self.bias = None
        
        # Initialize LogLoss history
        self.LogLoss_history = []
        self.weights_history = []
        
    def _calculate_sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X_train, y_train):
        m = X_train.shape[0]
        self.weights = np.zeros(X_train.shape[1])
        self.bias = 0.0
        
        for _ in range(self.max_iter):
            linear_model = np.dot(X_train, self.weights) + self.bias
            
            y_predicted = self._calculate_sigmoid(linear_model)
            
            LogLoss = -np.mean(y_train * np.log(y_predicted) + (1 - y_train) * np.log(1 - y_predicted))
            
            dw = 1/m * np.dot(X_train.T, (y_predicted - y_train))
            db = 1/m * np.sum(y_predicted - y_train)
            
            self.weights = self.weights - self.learning_rate * dw 
            self.bias = self.bias - self.learning_rate * db      
            
            # Store LogLoss and weights for plotting
            self.LogLoss_history.append(LogLoss)
            self.weights_history.append(self.weights.copy())
            
    def predict(self, X_test):
        linear_model = np.dot(X_test, self.weights) + self.bias
        y_predicted = self._calculate_sigmoid(linear_model)
        y_predicted_class = [1 if i > 0.5 else 0 for i in y_predicted]
        return np.array(y_predicted_class)
    
    def predict_proba(self, X_test):
        linear_model = np.dot(X_test, self.weights) + self.bias
        y_predicted = self._calculate_sigmoid(linear_model)
        return np.column_stack((1 - y_predicted, y_predicted)) 
