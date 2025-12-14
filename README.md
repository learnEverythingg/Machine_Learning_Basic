#  Wine Quality Classification (Red vs White)
## Introduction
This project focuses on classifying wine samples into red or white categories based on physicochemical properties. The goal is to build a reproducible machine learning pipeline including:
- Preprocessing: Cleaning, outlier removal, feature scaling, and label encoding
- Exploratory Data Analysis (EDA): Visualizing distributions and feature correlations
- Classification: Using a custom Logistic Regression model for binary classification
This task helps identify key chemical features that distinguish red and white wines, which can assist wine producers in quality control and product profiling.

## Result
![Result](media/result.png)

## Project Structure
```text
project/
├── data/
│ ├── rawdata/
│ │ ├── winequality-red.csv
│ │ ├── winequality-white.csv
│ │ └── winequality.names
│ └── preprocessed/
│ └── combine_dataset.csv
├── media/
│ ├── red_hist.png
│ ├── white_hist.png
│ ├── red_white_comparison.png
│ └── correlation_heatmap.png
├── notebooks/
│ ├── prepare_data.ipynb
│ └── train.ipynb
├── scripts/
│ ├── prepare_data.py
│ └── train.py
├── src/
│ ├── preprocessing/
│ │ ├── outliers.py
│ │ ├── preprocess.py
│ └── models/
│ │ ├── logistic_custom_model.py
│ └── visualization.py
```
## Dataset Description
The dataset contains physicochemical measurements of wine samples, including: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
Two types of wine are included:
- Red wine
- White wine
The datasets are originally separated and later combined into a single dataset for training. The dataset is publicly available at the UCI Machine Learning Repository:
- https://archive.ics.uci.edu/dataset/186/wine+quality

## Explanation of the Pipeline Preprocessing
The preprocessing pipeline consists of the following steps:
1. Remove duplicated samples to avoid data leakage.
2. Outlier detection and removal using the Interquartile Range (IQR) method.
3. Feature selection by removing non-informative columns.
4. Label encoding of wine type (red = 0, white = 1).
5. Feature scaling using RobustScaler to reduce sensitivity to remaining outliers.
6. Dataset merging and shuffling for model training.
The overall preprocessing workflow is illustrated below:
![Pipeline](media/Preprocessing.png)

## Exploratory Data Analysis
The following histogram compares the distribution of each numeric feature between red and white wine samples:
![Histogram](media/red_white_comparison.png)
Most features show significant overlap, indicating that red and white wines share many similar chemical properties. However, for some features, there are clear and strong separations, which can be used to distinguish between the two wine types:
- residual sugar and alcohol: White wines have much higher values than red wines.
- volatile acidity and sulphates: Red wines have slightly higher average values.
The correlation heatmap shows the relationships between numeric features and highlights potential multicollinearity:
![Heatmap](media/correlation_heatmap.png)
- Detect relationships among features
- Evaluate feature contributions for classification
- Support feature selection

## Installation
1. Clone the repository:
```bash
git clone https://github.com/yourname/project.git
cd project
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Prepare the dataset:
```bash
python -m scripts.prepare_data
```
4. Train the model:
```bash
python -m scripts.train
```

## Model: Custom Logistic Regression
- Objective: Binary classification (Red vs White)
- Train/Test split: 80/20
- Evaluation metrics: Accuracy, Confusion Matrix, ROC-AUC
- Implementation: Gradient descent-based Logistic Regression