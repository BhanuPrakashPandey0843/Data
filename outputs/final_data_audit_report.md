# Final Data Audit Report

## WQI Correction Status
- Formula verified: `WQI = SUM(Wi * Qi) / SUM(Wi_available)`.
- Denominator uses only non-missing parameter weights.
- Missing parameters are skipped safely; zero-weight rows produce NaN WQI.
- Validation logging added for parameter count and effective weights.

## Outlier Detection and Handling
- Strategy used: `clip`.
- Rules:
  - pH: 0 to 14
  - EC: 0 to 10000
  - NO3: 0 to 500
  - TDS: 0 to 5000
  - Latitude: 5 to 40
  - Longitude: 65 to 100

### Violations Before Handling
- Train (2019-2022): {"pH": 0, "EC": 196, "NO3": 101, "TDS": 221, "Latitude": 2353, "Longitude": 2358}
- Test (2023): {"pH": 0, "EC": 252, "NO3": 54, "TDS": 0, "Latitude": 8, "Longitude": 3}

### Violations After Handling
- Train (2019-2022): {"pH": 0, "EC": 0, "NO3": 0, "TDS": 0, "Latitude": 0, "Longitude": 0}
- Test (2023): {"pH": 0, "EC": 0, "NO3": 0, "TDS": 0, "Latitude": 0, "Longitude": 0}
- Removed rows (train): 0
- Removed rows (test): 0

## Final Dataset (Dataset B Primary)
- Final train shape: (41895, 18)
- Final test shape: (15259, 18)
- Features used:
  - pH, EC, CO3, HCO3, Cl, SO4, NO3, PO4, TH, Ca, Mg, Na, K, F, SiO2, Latitude, Longitude
- Label column: `Label`

## Leakage-Free Confirmation
- Temporal split preserved: 2019-2022 train, 2023 test.
- WQI is not included in final features.
- Scaler fitted only on train and applied to test.
- No NaN labels in final datasets.
- No NaN feature values in final datasets.