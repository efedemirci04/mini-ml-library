import numpy as np



def compute_cost(X, y, w, b, lambda_ = 0.0):

    f = X @ w + b
    m = X.shape[0]

    sum_vector = (f - y) ** 2

    cost = np.sum(sum_vector) / (2 * m)

    regularized_cost = cost + (lambda_ / (2 * m)) * np.sum(w ** 2) 

    return regularized_cost


def compute_gradient(X, y, w, b, lambda_ = 0.0):


    f = X @ w + b

    m = X.shape[0]

    dj_dw = (1 / m) * (f - y) @ X + (lambda_ / m) * w

    dj_db = (1 / m) * np.sum(f - y)



    return dj_dw, dj_db



class LinearRegression:

    def __init__(self, alpha = 0.01, num_iters = 1000, lambda_ = 0.0):
        
        self.num_iters = num_iters
        self.alpha = alpha
        self.lambda_ = lambda_
        
    def fit(self, X, y):

        self.cost_history = []
        
        self.b = 0.0

        self.w = np.zeros(X.shape[1])


        for _ in range(self.num_iters):
            self.cost_history.append(compute_cost(X, y, self.w, self.b, self.lambda_))
            dj_dw, dj_db = compute_gradient(X, y, self.w, self.b, self.lambda_)

            self.w = self.w - self.alpha * dj_dw
            self.b = self.b - self.alpha * dj_db

        return self

    def predict(self, X):
        return X @ self.w + self.b


def zscore_normalize(X):

    mu = np.mean(X, axis = 0)

    sigma = np.std(X, axis = 0)

    x_norm = (X - mu) / sigma

    return x_norm, mu, sigma



def sigmoid(z):

    return 1 / (1 + np.exp(-z))
    

def compute_cost_logistic(X, y, w, b, lambda_ = 0.0):


    f = sigmoid(X @ w + b)
    m = X.shape[0]
    cost = (-1) / m * np.sum(y @ np.log(f) +  (1 - y) @ np.log(1 - f))

    regularized_cost = cost + (lambda_ / (2 * m)) * np.sum(w ** 2)

    return regularized_cost

def compute_gradient_logistic(X, y, w, b, lambda_ = 0.0):


    f = sigmoid(X @ w + b)

    m = X.shape[0]
    
    dj_dw = (1 / m) * (f - y) @ X + (lambda_ / m) * w
    
    dj_db = (1 / m) * np.sum(f - y)
    
    
    
    return dj_dw, dj_db
        

class LogisticRegression:
    def __init__(self, alpha = 0.01, num_iters = 1000, lambda_ = 0.0):
        
        self.num_iters = num_iters
        self.alpha = alpha
        self.lambda_ = lambda_

        
    def fit(self, X, y):

        self.cost_history = []
        
        self.b = 0.0

        self.w = np.zeros(X.shape[1])


        for _ in range(self.num_iters):
            self.cost_history.append(compute_cost_logistic(X, y, self.w, self.b, self.lambda_))
            dj_dw, dj_db = compute_gradient_logistic(X, y, self.w, self.b,self.lambda_)

            self.w = self.w - self.alpha * dj_dw
            self.b = self.b - self.alpha * dj_db

        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
    
    