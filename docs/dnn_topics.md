# Deep Neural Network Topics in Trip Decider

This guide explains the DNN used by Trip Decider. It follows the implementation in `backend/scripts/train_model.py` and `backend/app/engine.py` so the theory matches the code.

## 1. What is a deep neural network?

A deep neural network (DNN) is a neural network with multiple layers of trainable computations. Each layer transforms the values it receives. During training, the model adjusts its weights and biases so its predictions better match the training targets.

Trip Decider uses a feed-forward, fully connected network: each feature vector moves from the input layer through hidden layers to one output. It does not use recurrent or convolutional layers.

## 2. A neuron, weights, and bias

A neuron calculates a weighted sum of its inputs, adds a bias, and applies an activation function:

```text
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
output = activation(z)
```

The weights determine how strongly input values affect the result. The bias shifts the result. Both are learned from data.

## 3. Features and preprocessing

The model scores one traveler–destination pair at a time. The encoder combines normalized numeric values (such as budget, trip length, month, cost range, and crowd level) with fixed-order indicators for destination types, activities, climate, travel style, companions, and seasonal fit. The same `encode` function is used by the training script and API, keeping feature order consistent.

## 4. Hidden layers and ReLU

The hidden Dense layers contain trainable neurons. Their ReLU activation is `max(0, z)`. ReLU adds nonlinearity, which lets a stack of layers represent more than a single linear relationship.

The hidden widths in this project are 128, 64, and 32 neurons. These values are design choices, or hyperparameters; training does not automatically prove they are optimal.

## 5. Forward propagation

Forward propagation passes an encoded feature vector through each layer to produce a prediction. In Trip Decider, the vector passes through Dense(128, ReLU), batch normalization, dropout, Dense(64, ReLU), dropout, Dense(32, ReLU), and a one-unit sigmoid output. During inference, dropout is disabled.

## 6. Sigmoid output and score meaning

The sigmoid function maps a number to the interval `(0, 1)`. Trip Decider uses this output as a model-generated suitability score, which the interface displays as a percentage. The score is not a calibrated probability that someone will enjoy the destination.

## 7. Training labels and supervised learning

Supervised learning fits examples that have input features and target values. The project creates 5,000 seeded synthetic traveler profiles and pairs each profile with all 64 destinations, giving 320,000 traveler–destination examples. A documented rule calculates each target from attribute overlap and simple budget, duration, weather, and seasonal fit terms.

The labels make training reproducible, but they are not real traveler ratings. The model learns to approximate the designed rule, so its holdout metrics do not measure real-world satisfaction.

## 8. Loss function and optimization

Mean squared error (MSE) is the training loss. It averages squared differences between predictions and synthetic target scores. The optimizer is Adam, which adapts parameter updates using running estimates of gradient statistics.

## 9. Backpropagation and gradients

Backpropagation applies the chain rule to calculate how each trainable weight and bias contributed to the loss. An optimizer uses these gradients to update the parameters. Training repeats this process across batches and epochs so the loss can decrease.

## 10. Batch normalization and dropout

Batch normalization normalizes intermediate activations during training and has learned scale and offset parameters. Dropout randomly masks some activations during training as a regularization technique. This model uses dropout rates of 0.25 and 0.20. Both layers behave differently during inference: batch normalization uses its learned moving statistics, and dropout is off.

## 11. Epochs, batches, validation, and early stopping

An epoch is one pass through the training examples. A batch is the subset processed for one optimizer update; this project uses batches of 256. Training allows up to 12 epochs and uses a validation subset with early stopping (patience 2) that restores the best weights.

The script holds out 20% of generated pairs for final metrics. Because pairs are randomly split after profiles have been paired with every destination, examples from the same synthetic profile can appear in both train and test sets. A stronger next evaluation would split by profile before pairing, then compare with rule-based and content-based baselines.

## 12. Evaluation metrics

- **MAE** is the mean absolute difference between predicted and target scores.
- **RMSE** is the square root of mean squared error and gives larger errors more weight.
- **R²** compares model error with the variation in the target values; it is not a satisfaction score.

The saved run reports MAE 0.0570, RMSE 0.0758, and R² 0.7599 on 64,000 held-out synthetic examples. These values describe agreement with the generated targets only.

## 13. Inference and ranking

At request time, FastAPI encodes the supplied preferences with each destination, loads the trained Keras artifact, predicts a score for each candidate, and sorts candidates by score. The API then applies its budget/duration matching rules and attaches explanations from destination attributes.

## Key terms

| Term | Meaning in this project |
| --- | --- |
| Parameter | A learned weight or bias |
| Hyperparameter | A setting chosen before training, such as layer width, dropout rate, or batch size |
| Activation | A function applied to a neuron's weighted sum |
| Loss | The training objective that measures prediction error |
| Optimizer | The algorithm that updates model parameters using gradients |
| Overfitting | Fitting training examples so closely that performance on new examples gets worse |
| Inference | Using the trained model to score destinations for a request |
