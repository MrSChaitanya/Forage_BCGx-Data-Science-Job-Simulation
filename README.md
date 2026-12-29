# PowerCo SME Customer Churn: BCG X Data Science Job Simulation

A five-task project (Forage x BCG X) that investigates why small and medium-sized business (SME) customers leave the energy company PowerCo, and whether **price sensitivity** is the cause. It covers framing the problem, exploring the data, engineering features, training a churn model and presenting the findings to stakeholders.

## Project structure

```
.
├── task_1/   Hypothesis-testing email
├── task_2/   Exploratory data analysis (EDA), with images/ (charts used in this README)
├── task_3/   Feature engineering
├── task_4/   Modelling (Random Forest)
└── task_5/   Executive summary slide
```

| Folder | Contents |
|---|---|
| `task_1` | Email proposing how to test the price-sensitivity hypothesis |
| `task_2` | `client_data.csv`, `price_data.csv`, EDA notebook (`.ipynb`) |
| `task_3` | `client_data.csv`, `price_data.csv`, `merged_data.csv`, feature-engineering notebook (`.ipynb`), `engineered_data.csv` |
| `task_4` | `data_for_predictions.csv`, modelling notebook (`.ipynb`) |
| `task_5` | Executive summary slide (PDF) |

## Data

- **client_data.csv:** one row per customer (14,606 customers). Includes consumption, forecasts, margins, contract dates, subscribed power, sales channel and the target column `churn` (1 = left PowerCo, 0 = stayed).
- **price_data.csv:** monthly energy and power prices per customer for 2015 (off-peak, peak and mid-peak periods).
- **merged_data.csv:** client data plus price features (average price and December-minus-January change), saved at the end of Task 2.
- **data_for_predictions.csv:** the final dataset provided for Task 4 after the feature-engineering review.

About **9.7%** of customers churned, so the target is imbalanced.

## Tasks

### Task 1: Frame the problem (email)
Defines the business question (is churn driven by price sensitivity?) and sets out the data and analysis needed to test it.

### Task 2: Exploratory data analysis
- Cleans the data (missing values, duplicates, date conversion) and checks the price data.
- Compares churn by category and by numerical columns, using stacked histograms, box plots and a correlation heatmap.
- Combines price features with the client data and saves `merged_data.csv`.

**Main findings:** the power-subscription margin is the strongest clue (churn rises from about 6% to 15% from the lowest to the highest group). Newer customers churn more (about 15% within 3 years vs about 6% after 8+ years). Price changes during 2015 show almost no link with churn.

#### Key visualisations from Task 2

**1. Only about 1 in 10 customers churned (imbalanced target)**

![Churn target](task_2/images/01_churn_target.png)

**2. Churn rate by category:** the churn rate differs by sales channel (about 12% vs 6%) and by customer origin (about 12.6% vs 6%). Customers without gas churn a little more (about 10% vs 8%).

![Categorical columns vs churn](task_2/images/02_categorical_vs_churn.png)

**3. Margin columns split by churn** (blue = stayed, orange = churned): the three margin columns have a similar shape, with a few very high values.

![Margins vs churn](task_2/images/04_margins_vs_churn.png)

**4. Customer tenure:** newer customers churn more (13.5% at 3 years, falling to as low as 4.9% at 8 years; the 12-year group is an exception at 10%).

![Customer tenure vs churn](task_2/images/05_other_columns_tenure.png)

**5. Which columns separate churners the most?** Red bars: customers with high values churn more. Blue bars: they churn less. The power-subscription margin and customer tenure stand out.

![Columns that separate churners](task_2/images/07_columns_that_separate_churners.png)

**6. Correlation heatmap:** shows which columns are almost identical (for example gross and net margin), which helps decide what to drop.

![Correlation heatmap](task_2/images/08_correlation_heatmap.png)

**7. Monthly average prices in 2015:** prices are stable through the year.

![Monthly prices](task_2/images/09_monthly_prices.png)

**8. Price features vs churn:** every price feature has a very weak link with churn, which is why price is not the main driver.

![Price features vs churn](task_2/images/10_price_features_vs_churn.png)

More charts (consumption, forecast, subscribed power and KDE plots) are in the Task 2 notebook.

### Task 3: Feature engineering
Input: `merged_data.csv` and `price_data.csv`.
1. **Remove** repeated columns (for example the near-identical gross and net margins).
2. **Expand dates** into tenure and months-to-end/renewal/modification, plus month and year parts.
3. **Combine columns** into ratios and differences (for example `margin_per_power`, `net_margin_per_product`, `forecast_vs_actual_cons`).
4. **Combine datasets:** add price gaps, percentage change, volatility and maximum monthly jump, joined on `id`.

Text columns were encoded as numbers and skewed columns were log-transformed. In a quick check with the same Random Forest, AUC rose from **0.688 to 0.734** (one train/test split). The combined columns helped most, and the new price features added almost nothing.

### Task 4: Modelling
Trains a Random Forest (1000 trees, 75/25 stratified split) on `data_for_predictions.csv`.

| Metric (test set, default 0.5 cut-off) | Value |
|---|---|
| Accuracy | 0.908 |
| Precision | 0.763 |
| Recall | 0.082 |
| ROC AUC | 0.704 |

Accuracy is misleading here: a model that says "nobody churns" scores 0.903. The model catches only 29 of 355 churners at the default cut-off. With a cut-off of 0.2 it catches about 37% of churners at about 27% precision. The notebook explains the choice of metrics and concludes the model is **not yet satisfactory** on its own. Next steps include class weights, tuning, cross-validation, other models and richer features.

### Task 5: Executive summary
One slide for the steering committee:
- Discounts may not be the best way to cut churn.
- Churn is high in the SME division (nearly 10% of about 15k customers).
- Churn can be measured and predicted (contacting the top ~13% of customers by risk finds ~37% of churners).
- Price is not the main driver; margins, consumption and tenure matter more.

## How to run

1. Install Python 3.9+ and the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn jupyter`
2. Open each task's notebook in Jupyter or VS Code. Keep the notebook in the same folder as its CSV files, because the paths are relative.
3. Run the cells from top to bottom, in task order. Task 3 expects `merged_data.csv` produced by Task 2.

## Limitations

- Results come from a single train/test split, so numbers may shift slightly with a different split.
- The data description gives no units for the columns, so interpretations of units are assumptions.
- Price data covers 2015 only, so longer-term price effects are not tested.
- Feature importance shows what the model uses, not what causes churn.

## Next steps

- Improve the model (class weights, tuning, cross-validation, other algorithms, richer data such as complaints or competitor offers).
- Pilot a targeted retention offer on high-risk customers, with a control group, instead of a blanket discount.
- Set the risk cut-off by comparing the cost of an offer with the margin of each customer kept.
