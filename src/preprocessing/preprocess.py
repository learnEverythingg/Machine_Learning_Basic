import pandas as pd
from sklearn.preprocessing import RobustScaler, LabelEncoder
from .outliers import remove_outliers_high

def preprocess_red(df_red):
    df = df_red.copy()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Remove outliers
    limits = [
        'fixed acidity', 'volatile acidity', 'residual sugar',
        'chlorides', 'free sulfur dioxide',
        'total sulfur dioxide', 'pH', 'sulphates'
    ]
    df = remove_outliers_high(df, limits)

    # Drop & add columns
    df = df.drop(columns=['quality'])
    df['type'] = 'red'
    return df

def preprocess_white(df_white):
    df = df_white.copy()

    df = df.drop_duplicates()

    limits = [
        'fixed acidity', 'volatile acidity', 'citric acid',
        'residual sugar', 'chlorides',
        'free sulfur dioxide', 'total sulfur dioxide',
        'density', 'pH', 'sulphates'
    ]
    df = remove_outliers_high(df, limits)

    df = df.drop(columns=['quality'])
    df['type'] = 'white'
    df = df.sample(n=1255, random_state=42)
    return df

def build_features(final_df):
    df = final_df.copy()

    # Encode label
    label = LabelEncoder()
    df['type'] = label.fit_transform(df['type'])

    # Drop selected features
    df = df.drop(columns=['citric acid', 'alcohol'])

    # Scale
    scaler = RobustScaler()
    X = df.drop(columns=['type'])
    X_scaled = scaler.fit_transform(X)

    final_scaled = pd.DataFrame(
        X_scaled,
        columns=X.columns,
        index=df.index
    )
    final_scaled['type'] = df['type']

    return final_scaled

def combine_dataset(red_path, white_path, output_path):
    df_red = pd.read_csv(red_path, sep=';')
    df_white = pd.read_csv(white_path, sep=';')

    df_red = preprocess_red(df_red)
    df_white = preprocess_white(df_white)

    final_df = pd.concat([df_red, df_white], ignore_index=True)
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

    final_df = build_features(final_df)

    final_df.to_csv(output_path, index=False)
    return final_df