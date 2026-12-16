# Predicting Student Success and Dropout

CPSC 322 Final Project  
Cameron Kinsland and Justin Yi

## Project Description

This project uses machine learning to predict whether a student
will drop out, remain enrolled, or graduate.

We use a dataset from the UCI Machine Learning Repository containing
4,424 student instances. We compare three classifiers implemented
in our custom mysklearn package:

- k-Nearest Neighbors (kNN)
- Naive Bayes
- Random Forest

The classifiers are evaluated using accuracy, error rate,
precision, recall, F1 score, confusion matrices, and
five-fold cross-validation.

## How to Run

Install the required Python packages:

```bash
pip install numpy matplotlib tabulate graphviz scikit-learn pytest jupyterlab
```

Open `report.ipynb` in VS Code or Jupyter Notebook and run all
cells from top to bottom.

To run the unit tests, execute:

```bash
python -m pytest test_myclassifiers.py
```

## Project Organization

- `README.md` - Project description and instructions.
- `Project_proposal.ipynb` - Original project proposal.
- `report.ipynb` - Technical report, data analysis, visualizations,
  and classification results.
- `data/` - Original and cleaned student datasets.
- `mysklearn/` - Custom classifiers, evaluation functions,
  and supporting utility functions.
- `test_myclassifiers.py` - Unit tests for classifier implementations.

## Dataset Source

[Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)