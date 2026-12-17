"""Linear Regression: from a single line to a real dataset.

Two parts:
  1. From scratch: find the best line by hand on a tiny hand-made example
     and check that scikit-learn gives the same answer.
  2. In practice: predict CO2 emissions (out1, g/km) from engine size,
     number of cylinders and fuel consumption on a real table of 500 cars.

Run from the project root:
    python src/linear_regression.py

Outputs:
    figures/regression_line.png
    figures/actual_vs_predicted.png
    figures/residuals.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render plots to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "co2.csv"
FIGURES_DIR = ROOT / "figures"

TARGET = "out1"
FEATURES = ["engine", "cylandr", "fuelcomb"]
RANDOM_STATE = 42


def line(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def part1_from_scratch() -> None:
    """Find slope and intercept with two school formulas, then compare with sklearn."""
    line("Part 1: linear regression from scratch (hand-made data)")

    x = np.array([10.0, 15.0, 20.0, 25.0])
    y = np.array([20.0, 30.0, 40.0, 50.0])

    # The best line y = slope * x + intercept minimises the squared distance to the points.
    # For one feature there is a closed-form answer:
    #   slope     = sum((x - mean(x)) * (y - mean(y))) / sum((x - mean(x)) ** 2)
    #   intercept = mean(y) - slope * mean(x)
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    intercept = y.mean() - slope * x.mean()

    ours = slope * 50 + intercept

    model = LinearRegression().fit(x.reshape(-1, 1), y)
    theirs = model.predict(np.array([[50]]))[0]

    print(f"points x = {x.tolist()}  y = {y.tolist()}")
    print(f"from scratch : slope = {slope:.4f}, intercept = {intercept:.4f}, prediction for x=50 -> {ours:.2f}")
    print(f"scikit-learn : slope = {model.coef_[0]:.4f}, intercept = {model.intercept_:.4f}, prediction for x=50 -> {theirs:.2f}")
    print("same answer:", np.isclose(ours, theirs))
    print("meaning: each extra unit of x adds {:.1f} to y, and with x=0 we would start at {:.1f}.".format(slope, intercept))


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE)


def part2_check_data(df: pd.DataFrame) -> None:
    line("Part 2: look at the data before modelling")
    print(f"rows: {len(df)}, columns: {len(df.columns)} -> {', '.join(df.columns)}")
    print(f"missing values: {int(df.isna().sum().sum())}")
    print(f"exact duplicate rows: {int(df.duplicated().sum())} (kept: they are part of the original table)")
    print()
    print("range of each column:")
    summary = df.agg(["min", "mean", "max"]).T.round(2)
    print(summary.to_string())
    print()
    print("correlation with the target (1.0 = moves together, 0.0 = no straight-line link):")
    print(df.corr()[TARGET].drop(TARGET).round(3).to_string())


def part3_model(df: pd.DataFrame) -> None:
    line("Part 3: train on real car data")

    X = df[FEATURES]
    y = df[TARGET]

    # 80% of rows teach the model, 20% are kept unseen for an honest check.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"training rows: {len(X_train)}, test rows: {len(X_test)}")

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = r2_score(y_test, predictions)

    # A lazy baseline: always predict the average CO2 of the training set.
    baseline = np.full(len(y_test), y_train.mean())
    baseline_mae = mean_absolute_error(y_test, baseline)
    baseline_r2 = r2_score(y_test, baseline)

    print()
    print("on the unseen test rows:")
    print(f"  MAE  (average miss)          : {mae:.2f} g/km")
    print(f"  RMSE (punishes big misses)   : {rmse:.2f} g/km")
    print(f"  R2   (1.0 = perfect, 0 = guessing the average): {r2:.4f}")
    print(f"  baseline (always average)    : MAE {baseline_mae:.2f}, R2 {baseline_r2:.4f}")
    print(f"  average CO2 in test set      : {y_test.mean():.2f} g/km")

    print()
    print("what the model learned (change in CO2 for +1 unit of each feature):")
    for name, coef in zip(FEATURES, model.coef_):
        print(f"  {name:<10} {coef:+.2f} g/km")
    print(f"  intercept  {model.intercept_:+.2f} g/km (theoretical, when all inputs are zero)")

    print()
    print("example predictions for new cars:")
    new_cars = pd.DataFrame(
        [
            {"engine": 1.0, "cylandr": 4, "fuelcomb": 5.0},
            {"engine": 1.8, "cylandr": 4, "fuelcomb": 9.0},
            {"engine": 3.5, "cylandr": 6, "fuelcomb": 11.0},
            {"engine": 5.0, "cylandr": 8, "fuelcomb": 15.0},
        ]
    )
    new_cars["predicted_out1"] = model.predict(new_cars).round(1)
    print(new_cars.to_string(index=False))

    make_figures(df, y_test, predictions)


def make_figures(df: pd.DataFrame, y_test: pd.Series, predictions: np.ndarray) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    plt.rcParams["figure.dpi"] = 120

    # Figure 1: one feature against the target, with its own straight line.
    simple = LinearRegression().fit(df[["fuelcomb"]].to_numpy(), df[TARGET])
    grid = np.linspace(df["fuelcomb"].min(), df["fuelcomb"].max(), 100).reshape(-1, 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(df["fuelcomb"], df[TARGET], s=14, alpha=0.45, label="cars (500 rows)")
    ax.plot(grid, simple.predict(grid), color="crimson", linewidth=2, label="best straight line")
    ax.set_xlabel("fuel consumption (fuelcomb)")
    ax.set_ylabel("CO2 emissions (out1, g/km)")
    ax.set_title("CO2 emissions vs fuel consumption")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_line.png")
    plt.close(fig)

    # Figure 2: what the full model predicts vs what really happened (test rows only).
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test, predictions, s=22, alpha=0.65, label="test cars")
    low = float(min(y_test.min(), predictions.min()))
    high = float(max(y_test.max(), predictions.max()))
    ax.plot([low, high], [low, high], color="crimson", linestyle="--", label="perfect prediction")
    ax.set_xlabel("real CO2 (g/km)")
    ax.set_ylabel("predicted CO2 (g/km)")
    ax.set_title("Actual vs predicted (unseen test rows)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png")
    plt.close(fig)

    # Figure 3: what is left over after the model speaks (residuals).
    residuals = np.asarray(y_test) - predictions
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(predictions, residuals, s=20, alpha=0.65)
    ax.axhline(0, color="crimson", linestyle="--")
    ax.set_xlabel("predicted CO2 (g/km)")
    ax.set_ylabel("leftover error (real - predicted)")
    ax.set_title("Residuals on the test rows")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals.png")
    plt.close(fig)

    print()
    print("figures saved in:", FIGURES_DIR)


def main() -> None:
    part1_from_scratch()
    df = load_data()
    part2_check_data(df)
    part3_model(df)


if __name__ == "__main__":
    main()
