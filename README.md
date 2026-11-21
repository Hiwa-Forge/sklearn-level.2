# CO2 Emissions - Linear Regression, Level 2 🚀

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-orange)
![Pandas](https://img.shields.io/badge/Pandas-white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**Practical Linear Regression in action:** predict CO2 emissions (g/km) from engine size, number of cylinders and fuel consumption, using a real dataset.

## Dataset

`co2.csv` — 500 rows, 4 columns, no missing values.

| Column | Meaning |
|---|---|
| `engine` | Engine size (L) |
| `cylandr` | Number of cylinders (spelled `cylandr` in the file) |
| `fuelcomb` | Fuel consumption (L/100 km) |
| `out1` | CO2 emissions (g/km) — the target |

Note: the file contains 214 duplicate rows (286 unique rows out of 500). They were kept as-is, so the results below are reproducible from the file in this repo.

## What the notebook does

1. Loads `co2.csv` and inspects it (`head`, `describe`, missing values, duplicates)
2. Plots the distribution of CO2 emissions and checks correlations
3. Trains a `LinearRegression` model on `engine`, `cylandr`, `fuelcomb`
4. Evaluates it on a 20% test set (`random_state=42`)
5. Predicts CO2 for a new car: engine 1.8 L, 4 cylinders, 9.0 L/100 km → **about 200.3 g/km**

## Results

With `test_size=0.2` and `random_state=42`:

- **R²: 0.8531**
- **MAE: 22.40 g/km**
- **RMSE: 29.64 g/km**
- Coefficients: engine 10.38, cylinders 11.10, fuel consumption 7.45
- Intercept: 70.20

## How to run

```bash
pip install -r requirements.txt
jupyter notebook sklearn-level.2.ipynb
```

## Tech Stack

- Python
- Pandas & NumPy
- Scikit-learn
- Seaborn & Matplotlib

## License

Released under the MIT License — free to use and modify.

## Contact

- GitHub: @Hiwa-Forge
- Star ⭐ this repo if you like clean, working code.
