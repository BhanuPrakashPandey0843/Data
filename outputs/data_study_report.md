# Groundwater Data Study Report

## 1) Final cleaned dataset sizes
- 2019: 13,005 rows
- 2020: 6,756 rows
- 2021: 8,725 rows
- 2022: 13,421 rows
- 2023: 16,776 rows

## 2) Dual dataset readiness
- Dataset A (with TDS) train rows: 21,399
- Dataset A (with TDS) test rows (2023): 0
- Dataset B (without TDS) train rows: 41,907
- Dataset B (without TDS) test rows: 16,776

## 3) Missingness highlights
- 2019: SiO2: 78.33%, PO4: 65.01%, NO3: 11.50%, SO4: 2.99%, F: 2.34%
- 2020: SiO2: 58.33%, PO4: 57.27%, TDS: 38.20%, CO3: 15.75%, NO3: 5.99%
- 2021: TDS: 50.26%, SiO2: 47.76%, PO4: 45.96%, CO3: 1.00%, F: 0.49%
- 2022: TDS: 100.00%, SiO2: 100.00%, PO4: 10.12%, pH: 0.00%, EC: 0.00%
- 2023: TDS: 100.00%, SiO2: 100.00%, PO4: 49.04%, K: 9.05%, pH: 9.05%

## 4) WQI label distribution by year
- 2019: Unsafe (0): 3,572 (27.47%); Permissible (1): 5,386 (41.41%); Safe (2): 4,047 (31.12%)
- 2020: Unsafe (0): 1,699 (25.15%); Permissible (1): 2,913 (43.12%); Safe (2): 2,132 (31.56%); NaN: 12 (0.18%)
- 2021: Unsafe (0): 2,003 (22.96%); Permissible (1): 3,531 (40.47%); Safe (2): 3,191 (36.57%)
- 2022: Unsafe (0): 3,250 (24.22%); Permissible (1): 5,703 (42.49%); Safe (2): 4,468 (33.29%)
- 2023: Unsafe (0): 3,799 (22.65%); Permissible (1): 6,794 (40.50%); Safe (2): 4,666 (27.81%); NaN: 1,517 (9.04%)

## 5) Conclusion
- Data is training-ready for temporal ML experiments with strict 2019-2022 train and 2023 test split.
- Dataset B is the primary benchmark for temporal generalization because it preserves full test coverage.
- Dataset A remains scientifically useful for data quality-vs-quantity analysis, but 2023 TDS absence means no direct temporal test rows for A.
- High-missing features are retained and handled in preprocessing using train-only fitting to prevent leakage.