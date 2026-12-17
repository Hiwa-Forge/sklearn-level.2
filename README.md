# Linear Regression: From One Line to Real Car Data

A small, complete machine learning project. It starts with one line drawn by hand and ends with a model that predicts CO2 emissions of a car from three numbers.

No shortcuts: every number below comes from running `src/linear_regression.py`.

## What it does

1. **From scratch.** On four hand-made points, the best line is found with the two school formulas (slope and intercept). The result matches `scikit-learn` exactly: slope 2, intercept 0, prediction for x = 50 is 100.
2. **On real data.** A model is trained to predict CO2 emissions (`out1`, g/km) from engine size, number of cylinders and fuel consumption. 80% of the rows teach the model, 20% are kept unseen for an honest check.

## Results on the unseen test rows (100 cars)

| Measure | This model | Always guessing the average |
|---|---|---|
| MAE (average miss) | **22.40 g/km** | 67.13 g/km |
| RMSE (punishes big misses) | **29.64 g/km** | not shown |
| R2 (1.0 is perfect) | **0.853** | about 0.00 |

The average car in the test set emits 266.58 g/km, so the typical mistake is about 22 g/km. The model explains roughly 85% of the differences between cars in this table.

## What the model learned

Change in predicted CO2 for one extra unit of each input, keeping the others fixed:

| Input | Change in predicted CO2 |
|---|---|
| engine | +10.38 g/km |
| cylandr (cylinders) | +11.10 g/km |
| fuelcomb (fuel consumption) | +7.45 g/km |
| intercept | +70.20 g/km (theoretical starting point) |

Example predictions for cars that are not in the table:

| engine | cylandr | fuelcomb | predicted CO2 (g/km) |
|---|---|---|---|
| 1.0 | 4 | 5.0 | 162.2 |
| 1.8 | 4 | 9.0 | 200.3 |
| 3.5 | 6 | 11.0 | 255.0 |
| 5.0 | 8 | 15.0 | 322.6 |

## About the data

- File: `data/co2.csv`, 500 rows, 4 columns.
- Columns: `engine`, `cylandr`, `fuelcomb`, `out1` (target).
- No missing values.
- 214 rows are exact duplicates of another row. They were kept because they are part of the original table; removing them is a possible next experiment.
- All three inputs move strongly with the target: engine 0.878, fuelcomb 0.858, cylandr 0.852.

## Figures

![CO2 emissions vs fuel consumption](figures/regression_line.png)

![Actual vs predicted CO2](figures/actual_vs_predicted.png)

![Residuals on test rows](figures/residuals.png)

The first picture shows one input alone. The second shows the full model on cars it has never seen. The third shows what is left over after each prediction: a good model leaves random noise, not a visible pattern.

## How to run

```bash
pip install -r requirements.txt
python src/linear_regression.py
```

The script prints every number shown above and writes the three figures into `figures/`.

## Project structure

```
linear-regression/
  data/co2.csv                  the dataset
  figures/                      pictures made by the script
  src/linear_regression.py      the whole project in one readable file
  requirements.txt              libraries needed to run it
  LICENSE                       MIT
```

## Honest limitations

- The relationship is assumed to be a straight line. A curved model may fit better.
- The three inputs are strongly related to each other (engine and cylinders correlate at 0.918). Their coefficients describe the table, not cause and effect.
- The table looks synthetic or simplified, so numbers do not describe a specific real car.
- R2 is measured on one fixed test split, not cross-validation yet.

## License

MIT
