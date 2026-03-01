import argparse
from src.data.loader import load_data, split_data
from src.training.train_baseline import train as train_baseline
from src.training.train_transformer import train_transformer


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["baseline", "transformer"],
        help="Model type to train"
    )

    args = parser.parse_args()

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    if args.model == "baseline":

        scores, macro_auc = train_baseline(
            X_train, X_test, y_train, y_test
        )

        print("\nBaseline Results")
        for label, score in scores.items():
            print(f"{label}: {score:.4f}")

        print(f"\nMacro ROC-AUC: {macro_auc:.4f}")

    elif args.model == "transformer":

        train_transformer(
            X_train, X_test, y_train, y_test
        )


if __name__ == "__main__":
    main()