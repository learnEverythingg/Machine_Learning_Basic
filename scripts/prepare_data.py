from src.preprocessing.preprocess import combine_dataset

def main():
    combine_dataset(
        red_path="data/rawdata/winequality-red.csv",
        white_path="data/rawdata/winequality-white.csv",
        output_path="data/preprocessed/combine_dataset.csv"
    )

if __name__ == "__main__":
    main()