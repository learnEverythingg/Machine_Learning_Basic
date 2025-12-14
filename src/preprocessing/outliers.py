import pandas as pd
import matplotlib.pyplot as plt

def check_outliers(df):
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    total_outliers = 0
    for column in df.columns:
        outliers = df[(df[column] < lower_bound[column]) | (df[column] > upper_bound[column])]
        print(f'{column}: {len(outliers)}')
        total_outliers += len(outliers)

    percent_outliers = total_outliers / df.shape[0] * 100
    print(f'Total outliers: {percent_outliers:.2f}%')

    plt.figure(figsize=(12, 8))
    for i, column in enumerate(df.columns, 1):
        plt.subplot(4, 4, i)
        plt.boxplot(df[column])
        plt.title(column)
        plt.xticks([])

def remove_outliers_high(df, cols, percent=0.01):
    df_copy = df.copy()
    for col in cols:
        high = df_copy[col].quantile(1 - percent)
        df_copy = df_copy[df_copy[col] <= high]
    return df_copy.reset_index(drop=True)