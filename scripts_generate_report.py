from pathlib import Path
import json
import pandas as pd

base = Path(r"c:/Users/user/Desktop/Jasika")
proc = base / "data" / "processed"
out = base / "outputs"
out.mkdir(parents=True, exist_ok=True)

train = pd.read_parquet(proc / "cleaned_2019_2022.parquet")
test = pd.read_parquet(proc / "cleaned_2023.parquet")
labeled_train = pd.read_parquet(proc / "labeled_2019_2022_with_wqi.parquet")
labeled_test = pd.read_parquet(proc / "labeled_2023_with_wqi.parquet")

full = pd.concat([train, test], ignore_index=True)
labeled_full = pd.concat([labeled_train, labeled_test], ignore_index=True)

features = [
    "pH",
    "EC",
    "CO3",
    "HCO3",
    "Cl",
    "SO4",
    "NO3",
    "PO4",
    "TH",
    "Ca",
    "Mg",
    "Na",
    "K",
    "F",
    "TDS",
    "SiO2",
]

rows_by_year = full.groupby("Year").size().to_dict()
missing_by_year = {
    int(y): full[full["Year"] == y][features].isna().mean().to_dict()
    for y in sorted(full["Year"].dropna().unique())
}
label_dist = {
    int(y): labeled_full[labeled_full["Year"] == y]["Label"]
    .value_counts(dropna=False)
    .to_dict()
    for y in sorted(labeled_full["Year"].dropna().unique())
}

summary = {
    "rows_by_year": rows_by_year,
    "missing_by_year": missing_by_year,
    "label_distribution_by_year": label_dist,
    "dataset_a_train_rows": int((labeled_train["TDS"].notna()).sum()),
    "dataset_a_test_rows": int((labeled_test["TDS"].notna()).sum()),
    "dataset_b_train_rows": int(len(labeled_train)),
    "dataset_b_test_rows": int(len(labeled_test)),
}
(out / "data_study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

lines = []
lines.append("# Groundwater Data Study Report")
lines.append("")
lines.append("## 1) Final cleaned dataset sizes")
for y, c in rows_by_year.items():
    lines.append(f"- {int(y)}: {int(c):,} rows")

lines.append("")
lines.append("## 2) Dual dataset readiness")
lines.append(f"- Dataset A (with TDS) train rows: {summary['dataset_a_train_rows']:,}")
lines.append(f"- Dataset A (with TDS) test rows (2023): {summary['dataset_a_test_rows']:,}")
lines.append(f"- Dataset B (without TDS) train rows: {summary['dataset_b_train_rows']:,}")
lines.append(f"- Dataset B (without TDS) test rows: {summary['dataset_b_test_rows']:,}")

lines.append("")
lines.append("## 3) Missingness highlights")
for y in sorted(missing_by_year):
    miss = missing_by_year[y]
    top = sorted(miss.items(), key=lambda kv: kv[1], reverse=True)[:5]
    top_txt = ", ".join([f"{k}: {v * 100:.2f}%" for k, v in top])
    lines.append(f"- {y}: {top_txt}")

lines.append("")
lines.append("## 4) WQI label distribution by year")
label_map = {2.0: "Safe (2)", 1.0: "Permissible (1)", 0.0: "Unsafe (0)"}
for y in sorted(label_dist):
    d = label_dist[y]
    total = sum(int(v) for v in d.values()) if d else 0
    chunks = []
    for k, v in sorted(d.items(), key=lambda kv: str(kv[0])):
        name = label_map.get(float(k), str(k)) if str(k) != "nan" else "NaN"
        pct = (int(v) / total * 100) if total else 0
        chunks.append(f"{name}: {int(v):,} ({pct:.2f}%)")
    lines.append(f"- {y}: " + "; ".join(chunks))

lines.append("")
lines.append("## 5) Conclusion")
lines.append("- Data is training-ready for temporal ML experiments with strict 2019-2022 train and 2023 test split.")
lines.append("- Dataset B is the primary benchmark for temporal generalization because it preserves full test coverage.")
lines.append("- Dataset A remains scientifically useful for data quality-vs-quantity analysis, but 2023 TDS absence means no direct temporal test rows for A.")
lines.append("- High-missing features are retained and handled in preprocessing using train-only fitting to prevent leakage.")

(out / "data_study_report.md").write_text("\n".join(lines), encoding="utf-8")
print({"report": str(out / "data_study_report.md"), "summary": str(out / "data_study_summary.json")})
