# ML-DLOps Minor Exam - Answers Sheet

## Q1. [Docker-B] [10 Marks | ~30 Minutes]

**2. Write the content of your final requirements.txt below:**
```text
torch
torchvision
numpy
scikit-learn
Pillow
matplotlib
seaborn
wandb
datasets
huggingface_hub
```

**5. Write the commands used for building the image and running the container:**
_Building the image:_
`docker build -t minor_exam_image .`

_Running the container:_
`docker run -it --name pytorch_container minor_exam_image /bin/bash`

**6. Report the following on the test set:**
- Overall Accuracy: __________
- F1 Score: __________
- Take input as image Data/test/7/6561.png and print output here: __________
- Class 7 Accuracy: __________

_Note: The confusion matrix has been plotted and saved as `confusion_matrix.png`._

**7. Create a new empty Docker container with a different name. Set up all dependencies again from scratch.**
_Write the commands used:_
- Container creation: `docker run -it --name fresh_pytorch_container python:3.10-slim /bin/bash`
- Dependencies installation: `pip install torch torchvision numpy scikit-learn pillow matplotlib seaborn wandb datasets huggingface_hub`


---


## Q2. [HuggingFace-B]: CIFAR-10 Image Classification [20 Marks | ~60 Minutes]

**10. Report the following on your exam sheet:**
**a. Test Accuracy:** __________

**b. Class-wise Accuracy for each class:**
- Class 0 (airplane): __________
- Class 1 (automobile): __________
- Class 2 (bird): __________
- Class 3 (cat): __________
- Class 4 (deer): __________
- Class 5 (dog): __________
- Class 6 (frog): __________
- Class 7 (horse): __________
- Class 8 (ship): __________
- Class 9 (truck): __________


---

## FINAL SUBMISSION: GitHub Push Commands

To properly submit your exam by pushing all outputs (`.png` files, `.py` files, `.txt`, `Dockerfile`) to GitHub on the `Minor_Exam` branch as per the guidelines, first exit the docker containers or open a new terminal tab at `/Users/sahilpreetsingh/Desktop/Minor_Exam/` and run exactly these lines in order:

```bash
git branch -M Minor_Exam
git add target_files_here_if_needed
git add .
git commit -m "Final exam submission with Docker files, Py scripts, and evaluation plots"
git push -u origin Minor_Exam
```
