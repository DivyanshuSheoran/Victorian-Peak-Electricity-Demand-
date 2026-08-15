# Predicting Peak Electricity Demand Days in Victoria

Analysis for RMIT Individual Task 1, examining whether peak electricity demand
days in Victoria can be predicted in advance from weather and calendar
information.

## Data sources

- **AEMO aggregated price and demand**, region VIC1, 2021–2025 — fetched by the
  notebook at runtime from the public archive. Roughly 460,000 interval records
  covering demand (MW) and regional reference price ($/MWh).
- **Bureau of Meteorology daily temperature**, station 086338 Melbourne
  (Olympic Park) — daily maximum and minimum, included in `data/` because the
  BOM export links are session-specific and cannot be fetched programmatically.

## Contents

- `task1_analysis.ipynb` — full analysis, runnable top to bottom
- `data/` — Bureau of Meteorology source files
- `figures/` — generated plots and results tables

## Running it

Requires Python with pandas, NumPy, scikit-learn and Matplotlib. Run the
notebook in order. The AEMO download loop takes a few minutes on first run and
caches to `data/vic_demand_raw.csv` afterwards.

---

## What this project is about

Electricity retailers buy power on a wholesale market where the price moves
continuously. On most days that price is unremarkable. On a small number of
days, demand across the state spikes and the price rises sharply — in this
dataset, maximum prices averaged $1,476/MWh on peak days against $264 on
ordinary days.

A retailer that anticipates those days can hedge its position in advance. One
that does not absorbs the difference. That makes the question a commercial one
rather than a purely technical one: **can peak days be identified before they
happen, using information available at forecast time?**

## How the analysis works

**1. Building the dataset.** AEMO demand data arrives at five-minute
resolution and is aggregated to one row per day, taking the daily maximum
demand. This is joined to BOM daily maximum and minimum temperature on the
date. Three days had missing temperature readings and were dropped, leaving
1,823 complete daily observations.

**2. Defining the target.** A day is labelled a peak day if its maximum demand
falls in the top decile across the full period — a threshold of 7,466 MW, which
captures 183 of 1,823 days. This is a judgement call: a stricter definition
would leave too few positive examples to learn from, a looser one would stop
meaning anything unusual.

**3. Choosing features deliberately.** Six predictors are used — daily maximum
and minimum temperature, month, day of week, day of year, and a weekend
indicator. Price is deliberately **excluded**. Price and demand are determined
simultaneously in the wholesale market, so including price would leak the
outcome into the features and inflate performance. Price is retained for
interpretation only.

**4. Splitting in time, not at random.** Training uses 2021–2024, testing uses
2025. A random split would let the model learn from days occurring after those
it predicts, producing results that would not survive deployment.

**5. Establishing a baseline.** Before fitting anything, a trivial classifier
that predicts "not a peak day" every single time is scored. It achieves 78.2%
accuracy while detecting zero peak days. Any real model has to be judged
against that floor.

**6. Comparing two models.** A random forest and a gradient boosting classifier
are trained on the same features and evaluated on the same held-out year.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| All-negative baseline | 0.782 | — | 0.000 | 0.000 | — |
| Random forest | 0.871 | 0.921 | 0.443 | 0.598 | 0.937 |
| Gradient boosting | 0.846 | 0.871 | 0.342 | 0.491 | 0.930 |

### Finding 1 — Victorian peaks are winter-driven

July (54 peak days) and June (44) dominate the five-year record. April and
October produced none at all. This runs against the common assumption that
summer air-conditioning load sets the peaks. In Victoria, heating does.

### Finding 2 — the temperature relationship is U-shaped

Mean maximum temperature on peak days is 20.2 °C, against 20.3 °C on ordinary
days — almost identical. Taken at face value this suggests temperature is
irrelevant. It is not: `temp_max` is the highest-ranked feature in both models
(0.446 and 0.573 respectively).

The explanation is that demand rises at *both* temperature extremes. Heating
load below roughly 15 °C and cooling load above roughly 30 °C cancel out in the
average. Tree-based models recover both arms by splitting on thresholds; a
linear model on the same feature would have found almost nothing. This is the
central justification for the model class chosen.

### Finding 3 — the two data sources are complementary

An ablation refitting gradient boosting on each source separately:

| Features | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Calendar only (AEMO dates) | 0.667 | 0.076 | 0.136 | 0.863 |
| Weather only (BOM) | 0.731 | 0.241 | 0.362 | 0.896 |
| Both sources | 0.871 | 0.342 | 0.491 | 0.930 |

Combining beats either source alone, so the sources are complementary rather
than contradicting — contradiction would show as combined performance falling
*below* the better single source.

The calendar result needs care. Its AUC of 0.863 against an F1 of 0.136 means
calendar features rank winter days correctly but rarely cross the default
decision threshold. Dismissing calendar as uninformative on F1 alone would be
wrong. **Calendar identifies when peaks are possible; temperature identifies
which of those days actually peaks.**

### Finding 4 — the binding constraint was the threshold, not the algorithm

The random forest produced only three false positives across an entire year
(precision 0.921) but identified just 35 of 79 peak days (recall 0.443). It is
accurate but cautious — well calibrated for the wrong objective, given that a
missed peak is far more costly than an unnecessary hedge.

ROC-AUC is nearly identical across the two models (0.937 vs 0.930) while F1
differs materially (0.598 vs 0.491). Both rank days almost equally well; the
gap reflects where each decision boundary falls. The random forest received
`class_weight="balanced"`, gradient boosting has no equivalent parameter and
received no imbalance correction. **The random forest should therefore not be
concluded to be the better algorithm.**

Lowering the gradient boosting threshold from 0.50 to 0.15 confirms this:

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 | 0.871 | 0.342 | 0.491 |
| 0.30 | 0.900 | 0.456 | 0.605 |
| 0.15 | 0.854 | 0.519 | 0.646 |
| 0.10 | 0.800 | 0.557 | 0.657 |

Recall rises from 0.342 to 0.519 while precision falls only from 0.871 to
0.854. For a retailer that is an obviously favourable trade. Note that this
threshold was selected against test data and is **diagnostic only** — a
deployed system would tune it on a validation split.

### Finding 5 — peak frequency is rising

Peak days per year climb from 10 in 2021 to 79 in 2025 against a fixed
threshold, with mean peak demand rising from 5,922 MW to 6,494 MW. This
reflects genuine demand growth, COVID suppression of 2021, and the change in
AEMO's sampling interval. It produces a real distribution shift between
training (7.1% positive) and test (21.8%), which depresses recall and is a
structural feature of the problem rather than a modelling error.

## Limitations

- **Observed temperature, not forecasts.** A deployed system would use
  predicted temperature, which carries its own error. Real-world performance
  would be lower than reported here.
- **A single weather station** represents a state spanning roughly nine degrees
  of longitude. Regional Victoria is not directly captured.
- **The fixed threshold interacts with the demand trend**, making later years
  structurally more likely to be classified as peaks.
- **Public holidays are not modelled**, despite having load profiles similar to
  weekends.
- **Impurity-based feature importances** are known to be biased toward
  high-cardinality continuous features; permutation importance would be the
  more defensible alternative.

## Conclusion

Peak demand days in Victoria are predictable enough to act on. They are driven
by winter heating rather than summer cooling, they require both weather and
calendar information to identify reliably, and the practical value comes less
from the choice of algorithm than from deciding how cautious the decision rule
should be. Both models rank days well; what determines whether that ranking is
commercially useful is where the line is drawn.
