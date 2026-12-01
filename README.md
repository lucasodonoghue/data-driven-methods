# Data-driven methods in Python

Coursework from the Data-Driven Methods module (AERO40041) of my MEng Mechanical Engineering at the University of Manchester (2025). It covers three methods:

1. **Linear regression by stochastic gradient descent**, written from scratch with both mean squared error and mean absolute error loss
2. **A neural network classifier**, written from scratch in NumPy with hand-derived backpropagation
3. **Gaussian Process Regression (GPR) surrogates** of aerofoil lift and drag built from CFD results

The regression and neural network code uses only NumPy for the maths, with no machine learning libraries, so every gradient and update step is visible in the code.

## 1. Linear regression with stochastic gradient descent

`linear_regression/` fits a straight line $\hat{y} = wx + b$ to measurements of heat transfer rate $\dot{Q}$ through a window against the temperature difference $\Delta T$ across it (`window_heat.csv`, 24 points).

Each epoch visits every data point once in a random order and updates $w$ and $b$ after each point.

**Mean squared error** (`LinearRegression_SGD.py`). For one point with error $e_i = y_i - (wx_i + b)$, the loss $e_i^2$ has gradients

$$
\frac{\partial L}{\partial w} = -2x_i e_i, \qquad \frac{\partial L}{\partial b} = -2e_i
$$

and the parameters are updated as $w \leftarrow w - \alpha\,\partial L/\partial w$ and $b \leftarrow b - \alpha\,\partial L/\partial b$, with learning rate $\alpha = 10^{-4}$.

**Mean absolute error** (`LinearRegression_MAE.py`). The loss $\lvert e_i \rvert$ has gradients

$$
\frac{\partial L}{\partial w} = -\operatorname{sign}(e_i)\,x_i, \qquad \frac{\partial L}{\partial b} = -\operatorname{sign}(e_i)
$$

so every step has the same size whatever the size of the error. That makes MAE less sensitive to outliers but means it needs a larger learning rate ($\alpha = 0.01$).

| Loss | $w$ (W/°C) | $b$ (W) | Final loss |
|---|---|---|---|
| MSE | ≈ 496 | ≈ 22 | MSE ≈ 595,000 W² |
| MAE | ≈ 506 | ≈ 34 | MAE ≈ 647 W |

Both fits give an overall conductance (the slope, $UA$) of about 500 W/°C. The small spread between runs comes from the random visiting order.

<p>
<img src="docs/figures/linear_regression_mse_fit.png" width="45%">
<img src="docs/figures/linear_regression_mse_loss.png" width="45%">
</p>

## 2. Neural network classifier

`neural_network/NeuralNetwork_classification.py` trains a fully connected network to separate two interleaved, crescent-shaped classes of points (300 training points, 80 validation points). A straight line can't separate them, so the network has to learn a curved boundary.

**Architecture:** 2 inputs, one hidden layer with $\tanh$ activation and 1 sigmoid output giving the probability of class 1.

$$
\mathbf{a}_1 = \tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1), \qquad a_2 = \sigma(\mathbf{W}_2\mathbf{a}_1 + \mathbf{b}_2)
$$

**Training:** binary cross-entropy loss, $L = -\left[y\ln a_2 + (1-y)\ln(1-a_2)\right]$, minimised by stochastic gradient descent. With a sigmoid output, the gradient of the loss with respect to the output pre-activation simplifies to $a_2 - y$. That error is then passed back through $\mathbf{W}_2$ and the $\tanh$ derivative $1 - \tanh^2$ to get the hidden-layer gradients. Weights start as small random values and biases at zero.

**Hyperparameter search:** every combination of 3, 5 and 10 hidden neurons with learning rates of 0.001, 0.01 and 0.05, each trained for 1,000 epochs and scored on the validation set.

| Hidden neurons | α = 0.001 | α = 0.01 | α = 0.05 |
|---|---|---|---|
| 3 | 87.50% | 100% | 100% |
| 5 | 87.50% | 100% | 100% |
| 10 | 86.25% | 100% | 100% |

At α = 0.001 the network hasn't escaped the plateau after 1,000 epochs and only finds a roughly linear boundary. At α = 0.01 and above, even 3 hidden neurons are enough to classify every validation point correctly. The plot shows the predicted probability across the input space for the last configuration trained, with the 0.5 decision boundary in black.

<img src="docs/figures/neural_network_decision_boundary.png" width="50%">

## 3. GPR surrogates of aerofoil performance

`gpr_surrogate/` builds surrogate models of a cambered NACA 4-digit aerofoil from 20 CFD simulations. The maximum camber was fixed at $m = 4$ while two parameters were varied:

- $q_1 = p$, the position of maximum camber, between 1.5 and 5.0
- $q_2 = t$, the thickness-to-chord ratio (%), between 12 and 25

The 20 designs were chosen by Latin Hypercube Sampling and each was run in OpenFOAM to get the lift and drag coefficients. `doeList.dat` holds the results, with columns: sample number, $m$, $p$, $t$, $C_D$, $C_L$.

A separate GPR with a radial basis function kernel is fitted to $C_L$, $C_D$ and $C_D/C_L$:

$$
k(\mathbf{q}, \mathbf{q}') = \sigma_f^2 \exp\left(-\frac{\lVert \mathbf{q} - \mathbf{q}' \rVert^2}{2\ell^2}\right)
$$

Each surrogate predicts a mean and a standard deviation over a 50 × 50 grid of the design space. The standard deviation shows where the surrogate is least certain, which is where extra CFD runs would be most useful.

| Objective | $p$ | $t$ | Predicted value |
|---|---|---|---|
| Maximum $C_L$ | 5.00 | 25.0 | $C_L$ ≈ 0.949 |
| Minimum $C_D$ | 1.86 | 12.0 | $C_D$ ≈ 0.146 |
| Minimum $C_D/C_L$ | 1.64 | 12.0 | $C_D/C_L$ ≈ 0.161 |

Red points mark the 20 training samples.

![GPR surrogate of CL](docs/figures/gpr_cl.png)
![GPR surrogate of CD](docs/figures/gpr_cd.png)
![GPR surrogate of CD/CL](docs/figures/gpr_cd_cl.png)

## Running the code

```bash
git clone https://github.com/lucasodonoghue/data-driven-methods.git
cd data-driven-methods
pip install -r requirements.txt

cd linear_regression && python LinearRegression_SGD.py && python LinearRegression_MAE.py && cd ..
cd neural_network && python NeuralNetwork_classification.py && cd ..
cd gpr_surrogate && python gpr_aerofoil_surrogate.py
```

Each script reads its data from its own folder, so run it from inside that folder. The neural network trains nine models and takes about a minute.

## Author

Lucas O'Donoghue, MEng Mechanical Engineering, University of Manchester. [LinkedIn](https://www.linkedin.com/in/lucas-o-donoghue-18537636b/)

Released under the MIT License.
