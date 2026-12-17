# CNN Adversarial Robustness Evaluation (FGSM)

A small experiment that trains a convolutional neural network (CNN) on handwritten digits and then attacks it with the **Fast Gradient Sign Method (FGSM)** to see how much noise it takes to change the model's prediction.

## Overview

A simple CNN is trained on MNIST and reaches about 98.6% validation accuracy after three epochs. An FGSM attack is then applied to a test image at four perturbation strengths (epsilon = 0, 0.05, 0.15, 0.3). The model keeps the correct answer at small epsilon values, but from epsilon = 0.15 it confidently predicts the wrong digit, even though a person can still clearly read the original digit. This shows how a model that looks accurate on clean data can be fooled by small, targeted pixel changes.

## Dataset

- **MNIST** handwritten digits, loaded with `tf.keras.datasets.mnist`
- 60,000 training images and 10,000 test images, 28 x 28 grayscale, 10 classes (digits 0 to 9)
- Pixel values scaled to the range [0, 1]
- 10% of the training set is held out for validation (`validation_split=0.1`)

## Method

### Model

| Layer | Details |
|---|---|
| Conv2D | 32 filters, 3 x 3 kernel, ReLU |
| MaxPooling2D | 2 x 2 |
| Flatten | |
| Dense | 64 units, ReLU |
| Dense | 10 units (logits, no softmax) |

- Optimizer: Adam (default settings)
- Loss: `SparseCategoricalCrossentropy(from_logits=True)`
- Training: 3 epochs

The output layer returns logits so the same loss function can be reused directly when computing the attack gradient.

### FGSM attack

FGSM builds an adversarial image in one step by moving every pixel in the direction that increases the model's loss:

```
x_adv = clip( x + epsilon * sign( ∇x Loss(model(x), y) ), 0, 1 )
```

1. Compute the loss of the model on the input image and its true label.
2. Use `tf.GradientTape` to get the gradient of the loss with respect to the input pixels.
3. Take the sign of the gradient and scale it by epsilon.
4. Add it to the image and clip the pixels back to [0, 1].

Epsilon values tested: **0, 0.05, 0.15, 0.3**

## Results

**Training** (final epoch): training accuracy 0.9860, validation accuracy 0.9862.

**FGSM attack on the first test image** (true label: 7):

| Epsilon | Model prediction | Correct? |
|---|---|---|
| 0 (clean) | 7 | Yes |
| 0.05 | 7 | Yes |
| 0.15 | 3 | No |
| 0.3 | 3 | No |

![Original vs adversarial image at epsilon 0.3](images/fgsm_example.png)

*Left: original test image (label 7). Right: the same image after an FGSM attack with epsilon = 0.3, predicted as 3.*

## Key findings

- High clean accuracy (about 98.6% on validation) does not mean the model is robust.
- A small perturbation (epsilon = 0.05) did not change the prediction for this image.
- From epsilon = 0.15 the prediction flipped from 7 to 3, while the digit is still easy for a person to read.
- The attack needs only one gradient computation per image, which makes FGSM a fast first test of a model's robustness.

## Limitations

- The attack was evaluated on **one test image**, so the results show the effect of FGSM but are not an accuracy measurement across the test set.
- No random seed is set, so training results and predictions can change slightly between runs.
- The model is intentionally small and trained for only a few epochs.

## Next step: accuracy across the full test set

The function below (not yet run in the notebook) measures test accuracy under attack for each epsilon. Running it would turn the single-image result into a full robustness curve.

```python
def fgsm_accuracy(model, x, y, eps, batch_size=256):
    correct = 0
    for i in range(0, len(x), batch_size):
        xb = tf.convert_to_tensor(x[i:i + batch_size], dtype=tf.float32)
        yb = tf.convert_to_tensor(y[i:i + batch_size], dtype=tf.int64)
        with tf.GradientTape() as tape:
            tape.watch(xb)
            loss = loss_object(yb, model(xb))
        adv = tf.clip_by_value(xb + eps * tf.sign(tape.gradient(loss, xb)), 0, 1)
        preds = tf.argmax(model(adv), axis=1)
        correct += int(tf.reduce_sum(tf.cast(preds == yb, tf.int32)))
    return correct / len(x)

for eps in [0, 0.05, 0.15, 0.3]:
    print(eps, fgsm_accuracy(model, x_test, y_test, eps))
```

| Epsilon | Test accuracy |
|---|---|
| 0 | _to be filled_ |
| 0.05 | _to be filled_ |
| 0.15 | _to be filled_ |
| 0.3 | _to be filled_ |

## How to run

**Google Colab (easiest):** upload `cnn_fgsm_robustness.ipynb` to Colab and choose *Runtime > Run all*. MNIST downloads automatically.

**Locally:**

```bash
pip install tensorflow numpy matplotlib jupyter
jupyter notebook cnn_fgsm_robustness.ipynb
```

## Project structure

```
.
├── cnn_fgsm_robustness.ipynb   # training, FGSM attack and visualisation
├── images/
│   └── fgsm_example.png        # original vs adversarial example
└── README.md
```

## Tech stack

Python, TensorFlow, Keras, NumPy, Matplotlib, Jupyter Notebook / Google Colab

## Reference

Goodfellow, I. J., Shlens, J., and Szegedy, C. (2015). *Explaining and Harnessing Adversarial Examples.* ICLR 2015.
