# CNN Adversarial Robustness Evaluation (FGSM)

## Overview
This project evaluates the resilience of a Convolutional Neural Network (CNN) trained on the MNIST dataset against **Fast Gradient Sign Method (FGSM)** adversarial attacks. By adding calculated gradient-based perturbations ($\epsilon$) to input images, this experiment demonstrates how minor pixel-level noise can cause high-confidence misclassification.

## Technologies Used
* **Language:** Python
* **Libraries:** TensorFlow, Keras, NumPy, Matplotlib
* **Environment:** Google Colab / Jupyter Notebook

## Key Results
A 2-layer CNN classifier achieved **98.62% validation accuracy** on clean MNIST images. Testing the model on a sample digit (`7`) across increasing perturbation levels ($\epsilon$) yielded the following results:

| Perturbation ($\epsilon$) | Original Label | Model Prediction | Status |
| :--- | :---: | :---: | :--- |
| **0.00** (Clean) | 7 | 7 | Correct |
| **0.05** (Low Noise) | 7 | 7 | Correct |
| **0.15** (Moderate Noise) | 7 | 3 | Misclassified |
| **0.30** (High Noise) | 7 | 3 | Misclassified |

## How to Run
1. Open the `.ipynb` notebook in Google Colab or Jupyter Notebook.
2. Run all cells sequentially to train the CNN model, generate FGSM adversarial examples, and visualize the clean vs. perturbed images.
