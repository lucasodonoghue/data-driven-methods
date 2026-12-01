import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 

#import data

train_df = pd.read_csv('classification_training.csv', index_col=0)
val_df = pd.read_csv('classification_validation.csv', index_col=0)

X_train = train_df[['x1', 'x2']].to_numpy()     
Y_train = train_df['y'].to_numpy().reshape(-1,1) 
X_val   = val_df[['x1', 'x2']].to_numpy()
Y_val   = val_df['y'].to_numpy().reshape(-1,1)


input_neurons = 2
hidden_neurons = 3  
output_neurons = 1
alpha = 0.0001       
epochs = 1000     

#initialise parameters to random small number

def initialise_params(input_size, hidden_size, output_size):
    rng = np.random.default_rng(seed=123456) 
    W1 = 0.03 * rng.random((hidden_size, input_size)) - 0.015
    W2 = 0.03 * rng.random((output_size, hidden_size)) - 0.015
    b1 = np.zeros((hidden_size, 1))
    b2 = np.zeros((output_size, 1))
    return W1, W2, b1, b2

W1, W2, b1, b2 = initialise_params(input_neurons, hidden_neurons, output_neurons)


#gradient

def Grad_tanh(x) :
    return 1. - np.tanh(x)**2

def sigmoid(z) :
    return 1 / (1 +np.exp(-z))


#forward loop

def forward(x, W1, W2, b1, b2):
    n1 = np.matmul(W1,x) + b1
    a1 = np.tanh(n1)
    
    n2 = np.matmul(W2,a1) +b2 
    a2 = sigmoid(n2)
    return n1, a1, n2, a2

# backwards loop

def backwards (x, y, n1, a1, n2, a2, W1, W2, b1, b2, alpha) :
    
    dL_da2 = a2 - y 
    
    f2_prime_n2 = np.ones_like(dL_da2)  
    
    f1_prime_n1 = Grad_tanh(n1)
    
    #calculate partial derivatives wrt each variable 
    dL_da1 = np.matmul(W2.T, (dL_da2*f2_prime_n2)) 
    
    dL_dW2 = np.matmul( (dL_da2 * f2_prime_n2), a1.T )
    dL_dW1 = np.matmul( (dL_da1 * f1_prime_n1), x.T )


    dL_db2 = (dL_da2 * f2_prime_n2)
    dL_db1 = (dL_da1 * f1_prime_n1)
  
    #update parameters 
    W1 = W1 - alpha*dL_dW1
    W2 = W2 - alpha*dL_dW2
    b1 = b1 - alpha*dL_db1
    b2 = b2 - alpha*dL_db2
    return W1, W2, b1, b2

#cost function

def cost(X, Y, W1, W2, b1, b2):
    
    c=0
    for i in range(len(X)):
        
        x_i = X[i].reshape(-1,1)  #reshape xi array for compatability
        y_i = Y[i].reshape(-1,1)  #reshape xi array for compatability
        
        _, _, _, a2 = forward(x_i, W1, W2, b1, b2)
        
        c += -(y_i * np.log(a2) + (1.0 - y_i) * np.log(1.0 - a2))

    
    c = c/float(len(X))
    
    c = np.sum(c)
    
    return c



def train(X, Y, W1, W2, b1,b2, alpha = 0.01, epochs=100):
    
    cost_history = []
    
    for j in range(epochs):
        
        indices = np. arange(len(X))
        np.random.shuffle(indices)  # shuffle indices 
        
        X_shuff = X[indices]
        Y_shuff = Y[indices]
        
        for i in range(len(X_shuff)):
             # reshape array 
            x_i = X_shuff[i].reshape(-1,1)   # (2,1)
            y_i = Y_shuff[i].reshape(-1,1)   # (1,1)
            
            n1, a1, n2,a2 = forward(x_i, W1, W2, b1, b2)
            
            W1, W2, b1, b2 = backwards(x_i, y_i, n1, a1, n2, a2, W1, W2, b1, b2, alpha)
            
        current_cost = cost(X, Y, W1, W2, b1, b2)
        cost_history.append(current_cost)
        
        if (j+1) % 100 == 0:
            print(f"Epoch {j+1}: cost = {current_cost:.4f}")
        
    return W1, W2, b1, b2, cost_history
             
#predict the class of each point
        
def predict_classes(X, W1, W2, b1, b2, threshold=0.5):
    preds = []
    for i in range(len(X)):
        x_i = X[i].reshape(-1,1)
        _, _, _, a2 = forward(x_i, W1, W2, b1, b2)
        preds.append(1 if a2 >= threshold else 0) # threshold of 0.5
    return np.array(preds)



#range of hidden/alpha/epochs 
hidden_candidates = [3, 5, 10]       
alpha_candidates  = [0.001, 0.01, 0.05]  
search_epochs     = 1000  


train_preds = predict_classes(X_train, W1, W2, b1, b2)
train_acc = np.mean(train_preds.reshape(-1,1) == Y_train)

val_preds = predict_classes(X_val, W1, W2, b1, b2)
val_acc = np.mean(val_preds.reshape(-1,1) == Y_val)



for h in hidden_candidates: # testing different hidden layers numbers 
    for lr in alpha_candidates: # testing different alpha rates 
        W1, W2, b1, b2 = initialise_params(input_neurons, h, output_neurons)
        
        W1, W2, b1, b2, cost_history = train(X_train, Y_train, W1, W2, b1, b2,alpha=lr, epochs=epochs)
        
        val_preds = predict_classes(X_val, W1, W2, b1, b2)
        val_acc   = np.mean(val_preds.reshape(-1,1) == Y_val)
        
        print(f"hidden={h:2d}, alpha={lr:.3f}  validation accuracy = {val_acc*100:.2f}%")
        
        
        
# plot mesh
num_points = 200
x, y = np.meshgrid(np.linspace(-1.5, 2.5, num_points),np.linspace(-1, 1.5, num_points))

grid_points = np.c_[x.ravel(), y.ravel()]  
Z = np.zeros(grid_points.shape[0])


for i, pt in enumerate(grid_points):
    x_pt = pt.reshape(-1, 1)  
    _, _, _, a2_pt = forward(x_pt, W1, W2, b1, b2)
    Z[i] = a2_pt[0, 0]   

Z = Z.reshape(x.shape)

plt.figure(figsize=(6, 6))
contour = plt.contourf(x, y, Z, levels=50, cmap='coolwarm')

cs = plt.contour(x, y, Z, levels=[0.5], colors='k', linewidths=2)
        
plt.scatter(X_train[:, 0], X_train[:, 1],c=Y_train.ravel(),cmap='bwr',edgecolors='k',alpha=0.8)

plt.xlabel('x1')
plt.ylabel('x2')
plt.grid(True)
plt.show()




        
        



