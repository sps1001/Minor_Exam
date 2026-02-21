# Minor Exam: CIFAR-10 Classification with ResNet-18

This repository contains the implementation and evaluation for the Minor Exam.

## Training Results (setB.pth)

### Metrics
- **Overall Accuracy**: 28.83%
- **F1 Score (Macro)**: 0.1718
- **Class 7 (Horse) Accuracy**: 0.00%

### Evaluation Plots
#### Confusion Matrix (Best Model)
![Confusion Matrix](confusion_matrix_new_best.png)

#### Class-wise Accuracy
![Class-wise Accuracy Bar](class_accuracy_bar.png)

#### Hyperparameter Tuning Curves
![Hyperparam Curves](hyperparam_curves.png)

#### Additional Confusion Matrices
![Confusion Matrix Alt](confusion_matrix_best_new.png)
![Confusion Matrix Initial](confusion_matrix.png)

## Project Structure
- `train.py`: Training script for CIFAR-10 subset.
- `evaluate.py`: Evaluation script for local model checkpoints.
- `experiment.py`: Hyperparameter tuning experiment script.
- `Dockerfile`: Containerization setup.
- `ANSWERS_TO_WRITE.md`: Final answers for the exam.
