# Tuning a Neural Network with Bayesian Optimization and GPyOpt

![Bayesian optimization convergence: best validation accuracy against the number of models trained, for an MLP on the sklearn digits dataset](convergence.png)

*Part of the Holberton School Machine Learning curriculum. This post describes how I used Bayesian optimization, through the GPyOpt library, to tune six hyperparameters of a neural-network digit classifier — and why this approach beats grid or random search when each trial is expensive.*

## The problem: hyperparameters are expensive to try

Training a model to test one combination of hyperparameters takes time. If I want to try a learning rate, a hidden-layer size, a regularization strength and a batch size, a grid search explodes combinatorially, and random search wastes trials on obviously bad regions. I wanted a method that **learns from each trial** and proposes the next one intelligently. That method is Bayesian optimization, and its engine is a Gaussian Process.

## What is a Gaussian Process?

A Gaussian Process (GP) is a way to model an unknown function from a handful of observed points. Instead of returning a single prediction at a new input, it returns a **distribution**: a mean (its best guess) and a variance (how uncertain it is). Near points it has already seen, the uncertainty is small; far from them, it is large.

Formally, a GP assumes that any finite set of function values follows a joint multivariate normal distribution, tied together by a **kernel** that measures similarity between inputs. I used the standard RBF kernel: two inputs that are close produce highly correlated outputs. Given observed points, the GP conditions this joint Gaussian on what it has seen and produces the mean and variance at any new input in closed form — which is exactly where the determinant and inverse of the covariance matrix come in.

In short: a GP is a **surrogate model**. It is cheap to evaluate and stands in for the real, expensive function (here, "train a network and measure its validation accuracy").

## What is Bayesian Optimization?

Bayesian optimization is a loop that uses the GP to decide where to sample next:

1. Fit a GP to the hyperparameter configurations tried so far and their scores.
2. Use an **acquisition function** to pick the next configuration — the one that best balances *exploitation* (sampling where the GP predicts a high score) and *exploration* (sampling where the GP is uncertain and might hide something better).
3. Train the model with that configuration, measure its score, add the result to the GP, and repeat.

I used **Expected Improvement (EI)** as the acquisition function: it favors points expected to improve on the best score seen so far, with a small jitter (0.01) to keep exploring. The whole point is that each expensive trial makes the *next* choice smarter — unlike grid or random search, which never learn.

## The model I chose to optimize

I optimized a **scikit-learn `MLPClassifier`** (a one-hidden-layer neural network) on the **digits dataset** (1,797 images of handwritten digits, 8×8 pixels, 10 classes). I split the data into train / validation / test (60 / 20 / 20, stratified) and standardized the features. The digits dataset is small enough that a full run of 30 trials finishes in minutes, which makes it ideal for demonstrating the method clearly.

## The six hyperparameters I tuned

| Hyperparameter | Search domain | Why it matters |
|---|---|---|
| Hidden units | {32, 48, 64, 80, 96, 128} | Capacity of the network |
| Learning rate | 10⁻⁴ to 10⁻¹·⁵ (log scale) | The single most sensitive knob |
| L2 regularization (alpha) | 10⁻⁶ to 10⁻² (log scale) | Controls overfitting |
| Batch size | {16, 32, 64, 128} | Gradient noise vs. speed |
| Adam beta_1 | 0.80 to 0.99 | Momentum of the optimizer |
| Validation fraction | 0.10 to 0.30 | Drives early stopping |

I chose these six because they span the three forces that decide whether a network generalizes: **capacity** (hidden units), **optimization** (learning rate, batch size, beta_1) and **regularization** (alpha, early-stopping fraction). Learning rate and alpha are searched on a **logarithmic scale**, because what matters is their order of magnitude, not a linear step — a lesson that is easy to get wrong.

## The metric I optimized

I optimized **validation accuracy** — a single, clear number that reflects how well the model classifies *unseen* digits. Because GPyOpt minimizes, the objective returns the **negative** validation accuracy. Accuracy is the right choice here because the digits classes are balanced; on an imbalanced problem I would have switched to F1 or balanced accuracy.

## Other design choices

- **Early stopping** inside each trial: every network stops training once its internal validation score stalls for 8 epochs (`n_iter_no_change=8`, `max_iter=120`). This keeps each of the 30 trials fast and prevents wasted epochs.
- **Checkpointing**: whenever a trial beats the best validation score, the model is saved with `joblib`, and the **filename encodes the chosen hyperparameters** (for example `mlp_h96_lr0.00101_alpha0.0001481_batch16_beta10.865_val0.10.joblib`), so the best configuration is readable at a glance.
- **A 30-evaluation budget**: 5 random initial points to seed the GP, then 25 GP-guided evaluations. `de_duplication=True` avoids re-testing the same configuration. The final report is written to `bayes_opt.txt`.
- **Fixed random seeds** throughout, for reproducibility.

## Results and conclusions

The best configuration reached **98.05% validation accuracy** and generalized to **96.94% on the held-out test set** — a genuine gap-check that the tuning did not simply overfit the validation set. The winning hyperparameters were: 96 hidden units, learning rate ≈ 0.0010, L2 ≈ 0.00015, batch size 16, beta_1 ≈ 0.865, validation fraction 0.10.

The convergence curve at the top tells the real story. The first five points are random; the best score sits at 0.9777 through the initial phase, then the GP-guided search finds a better region and jumps to **0.9805 at evaluation 11**, after which it plateaus. Bayesian optimization located a near-optimal configuration in about a dozen trials — far fewer than a grid over six dimensions would need.

Two conclusions stand out. First, **most of the gain came from the learning rate and regularization**, the two log-scaled parameters — confirming that searching them on the right scale is what makes the difference. Second, the plateau after evaluation 11 shows the model was already near the ceiling of what a single-hidden-layer MLP can extract from 8×8 digits; squeezing more would mean changing the *model*, not the hyperparameters.

## Final thoughts

Bayesian optimization turns hyperparameter tuning from brute force into something closer to reasoning: each expensive experiment updates a belief about the search space, and that belief guides the next experiment. Having coded a Gaussian Process and the Expected Improvement acquisition from scratch earlier in this project, seeing GPyOpt do the same thing on a real network made the theory click — the surrogate model and the acquisition function are not abstractions, they are the exact mechanism that found 98% accuracy in eleven trials.

---

*The convergence figure above is my own, generated from this experiment's `bayes_opt.txt` report.*
