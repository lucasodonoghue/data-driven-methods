import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 

df = pd.read_csv('window_heat.csv') # load dataset 
dT   = df['dT[C]'].to_numpy() # temperature difference 
Qdot = df['Qdot[W]'].to_numpy() # heat transfer rate 

w = 0
b= 0 
alpha = 0.01
epochs = 1000

#loss function

def loss(x, y, w, b):
    l=0
    for i in range(len(x)):
        l += abs(y[i] - (w * x[i] + b))
    l = l / float(len(x))
    return l


loss_history = []
N = len (dT) 

for epoch in range(epochs):
    indices = np.arange(N)
    np.random.shuffle(indices)  #randomise selection for SGD
    for i in indices:
        
        y_pred = w * dT[i] + b
        error = Qdot[i] - y_pred
        
        
        s = np.sign(error)
        
        dl_dw = -s *dT[i]  # gradient wrt w
        dl_db = -s         # gradient wrt b
        
        # update parameters
        w = w - alpha * dl_dw
        b = b - alpha * dl_db
        
    current_loss = loss(dT, Qdot, w, b)
    loss_history.append(current_loss)
    
    if (epoch+1) % 100 == 0:
        print(f"Epoch {epoch+1}: w = {w:.4f}, b = {b:.4f}, MAE loss = {current_loss:.4f}")

    
#plot

plt.figure(figsize=(6,4))

a = np.arange(1,1001,1)

plt.plot(a, loss_history, color='orange')
plt.title("MAE  vs. Epoch (Stochastic GD)")

plt.xlabel("Epoch")
plt.ylabel("MAE ")
plt.ylim(min(loss_history)-100,max(loss_history)+100)
plt.grid(True)

plt.figure(figsize=(6,4))
plt.scatter(dT, Qdot, marker='o', color='green', label='Data')
x_line = np.array([0, 25])
y_line = w * x_line + b
plt.plot(x_line, y_line, color='red')
plt.title("Linear Regression Fit (SGD)")
plt.xlabel("Temperature Difference ")
plt.ylabel("Heat Transfer Rate")
plt.legend()
plt.grid(True)
plt.show()
