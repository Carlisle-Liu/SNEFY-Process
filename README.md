# SNEFY-Process
SNEFY-Process Code Implementation

## Usage
Usage mirrors GPyTorch. SNEFY process models are instantiated with a training set of input/output data pairs, a GPyTorch likelihood, a feature extractor, an activation function and a neural network kernel. The neural network kernel must match the activation function. The size of the input, width, and size of the final layer must also be given.

```python
# Load data
train_x = ...
train_y = ...

# Instantiate model
feature_extractor = ...
likelihood = gpytorch.likelihoods.GaussianLikelihood()
def snake(z, a=0.5):
    return z + torch.sin(a*z)**2/a
model = ExactSPModel(train_x, train_y, likelihood, feature_extractor, snake, kernels.snake_kernel, 100, 10, 100)
model.train()

# Training loop
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for i in range(TRAINING_ITER):
            # Zero gradients from previous iteration
            optimizer.zero_grad()
            # Calc loss and backprop gradients
            loss = -model.log_marginal_likelihood(train_x, train_y,
                NOISE_VAR)
            loss.backward()
            print('Iter %d/%d - Loss: %.3f   noise: %.3f' % (
                i + 1, TRAINING_ITER, loss.item(),
                model.gp_model.likelihood.noise.item()
            ))
            optimizer.step()
```
