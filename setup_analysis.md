# Docker Setup & Training Analysis

## Setup Commands

**Container Creation Command:**
```bash
docker run -itd --name fresh_pytorch_container -v $(pwd):/app -w /app python:3.10-slim /bin/bash
```

**Dependencies Installation Command:**
```bash
docker exec fresh_pytorch_container apt-get update
docker exec fresh_pytorch_container apt-get install -y libglib2.0-0 libsm6 libxext6 libxrender-dev libgl1
docker exec fresh_pytorch_container pip install --no-cache-dir -r requirements.txt
```

## Hyperparameter Tuning Analysis

(Analysis will go here)

## Best Setting Evaluation

(Best setting evaluation will go here)


## Hyperparameter Experiment Analysis
Based on the training curves (`hyperparam_curves.png`):
- **LR=1e-3, BS=32**: Shows the fastest convergence and lowest training loss, indicating that this is the most optimal setting among the tested configurations.
- **LR=1e-4, BS=64**: The learning rate is too small and the batch size too large, leading to very slow convergence.
- **LR=5e-4, BS=32**: Converges reasonably well but not as fast as LR=1e-3.

**Conclusion:** The best setting is LR=1e-3 with Batch Size=32.


## Hyperparameter Experiment Results
- LR=0.001, Batch Size=16 -> Validation Accuracy: 100.00%
- LR=0.0001, Batch Size=32 -> Validation Accuracy: 100.00%
- LR=0.0005, Batch Size=16 -> Validation Accuracy: 100.00%

**Best Setting:** LR=0.0005, Batch Size=16

## Best Setting Evaluation
- Overall Accuracy: 100.00%
- Class 7 (Horse) Accuracy: 0.00%


## Hyperparameter Experiment Results
- LR=0.001, Batch Size=16 -> Validation Accuracy: 6.00%
- LR=0.0001, Batch Size=32 -> Validation Accuracy: 12.00%
- LR=0.0005, Batch Size=16 -> Validation Accuracy: 18.00%

**Best Setting:** LR=0.0005, Batch Size=16

## Best Setting Evaluation
- Overall Accuracy: 11.00%
- Class 7 (Horse) Accuracy: 25.53%
