
from pathlib import Path
import csv
import json
import warnings

import duckdb
import joblib
import numpy as np

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------- CONFIGURATION ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "sample_data" / "company_years.parquet"
MODEL_FILE = BASE_DIR / "bankruptcy_model.joblib"
REPORT_FILE = BASE_DIR / "model_evaluation.txt"
METRICS_FILE = BASE_DIR / "model_metrics.csv"
MATRIX_FILE = BASE_DIR / "confusion_matrix.csv"
IMPORTANCE_FILE = BASE_DIR / "feature_importance.csv"
COMPARISON_FILE = BASE_DIR / "model_comparison.csv"
JSON_FILE = BASE_DIR / "model_evaluation.json"
XLSX_FILE = BASE_DIR / "model_evaluation.xlsx"
PDF_FILE = BASE_DIR / "model_evaluation.pdf"
HTML_FILE = BASE_DIR / "model_evaluation.html"
MD_FILE = BASE_DIR / "model_evaluation.md"
XML_FILE = BASE_DIR / "model_evaluation.xml"
TSV_FILE = BASE_DIR / "model_metrics.tsv"
RTF_FILE = BASE_DIR / "model_evaluation.rtf"
DOCX_FILE = BASE_DIR / "model_evaluation.docx"

RANDOM_SEED = 42
MAX_ROWS = 200_000
THRESHOLD_OBJECTIVE = "f2"  # F2 gives more weight to detecting positive cases.

FEATURES = [
    "Current_assets/short_term_liabilities",
    "Total_liabilities/total_assets",
    "Net_profit/total_operating_revenue",
    "Net_profit/total_assets",
    "EBIT/financial_costs",
    "EBIT/total_assets",
    "Working_capital/total_assets",
]


def qi(name):
    """Safely quote a DuckDB column identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def write_csv(file_path, header, rows):
    with file_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def choose_threshold(y_true, probabilities):
    """Choose threshold on validation data only, maximizing F2."""
    thresholds = np.arange(0.05, 0.951, 0.01)
    results = []
    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(np.int8)
        score = fbeta_score(y_true, pred, beta=2, zero_division=0)
        results.append((float(score), float(threshold)))
    # On ties, prefer the higher threshold to avoid needless false alarms.
    return max(results, key=lambda x: (x[0], x[1]))


if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

# ---------------- LOAD DATA AND BUILD NEXT-YEAR TARGET ----------------
print("Inspecting dataset...")
con = duckdb.connect()
try:
    schema = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)", [str(DATA_FILE)]
    ).fetchall()
    available = {row[0].lower(): row[0] for row in schema}
    missing = [name for name in FEATURES if name.lower() not in available]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    feature_names_source = [available[name.lower()] for name in FEATURES]
    feature_sql = ", ".join(
        f"AVG(TRY_CAST(p.{qi(name)} AS DOUBLE)) AS {qi(name)}"
        for name in feature_names_source
    )
    next_feature_sql = ", ".join(
        f"a.{qi(name)}" for name in feature_names_source
    )

    query = f"""
    WITH conflicting_company_years AS (
        SELECT company, year
        FROM read_parquet(?)
        WHERE Insolvency_flag IS NOT NULL
        GROUP BY company, year
        HAVING COUNT(DISTINCT TRY_CAST(Insolvency_flag AS INTEGER)) > 1
    ),
    company_year AS (
        SELECT
            p.company,
            p.year,
            MAX(TRY_CAST(p.Insolvency_flag AS INTEGER)) AS label_now,
            {feature_sql}
        FROM read_parquet(?) p
        ANTI JOIN conflicting_company_years c USING (company, year)
        WHERE p.Insolvency_flag IS NOT NULL
        GROUP BY p.company, p.year
    ),
    future_labels AS (
        SELECT
            a.company,
            a.year,
            CAST(b.label_now AS INTEGER) AS target_next_year,
            {next_feature_sql}
        FROM company_year a
        JOIN company_year b
          ON a.company = b.company
         AND b.year = a.year + 1
        WHERE a.label_now = 0
    )
    SELECT *
    FROM future_labels
    USING SAMPLE reservoir({MAX_ROWS} ROWS)
    """
    print("Building one-year-ahead training records...")
    rows = con.execute(query, [str(DATA_FILE), str(DATA_FILE)]).fetchall()
finally:
    con.close()

if len(rows) < 1000:
    raise ValueError(f"Only {len(rows)} usable records found.")

companies = np.asarray([r[0] for r in rows])
years = np.asarray([r[1] for r in rows])
y = np.asarray([int(r[2]) for r in rows], dtype=np.int8)
X = np.asarray(
    [[np.nan if v is None else float(v) for v in r[3:]] for r in rows],
    dtype=np.float32,
)
X[~np.isfinite(X)] = np.nan

print(f"Rows: {len(y):,}")
print(f"Companies: {len(np.unique(companies)):,}")
print(f"Positive next-year cases: {int(y.sum()):,} ({y.mean():.2%})")

if np.unique(y).size != 2:
    raise ValueError("Target must contain both classes.")

# ---------------- GROUPED TRAIN / VALIDATION / TEST SPLIT ----------------
# No company is shared across these three splits.
split1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
trainval_idx, test_idx = next(split1.split(X, y, companies))

split2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_SEED + 1)
train_rel, val_rel = next(
    split2.split(
        X[trainval_idx],
        y[trainval_idx],
        companies[trainval_idx],
    )
)
train_idx = trainval_idx[train_rel]
val_idx = trainval_idx[val_rel]

X_train_raw, y_train = X[train_idx], y[train_idx]
X_val_raw, y_val = X[val_idx], y[val_idx]
X_test_raw, y_test = X[test_idx], y[test_idx]

for split_name, labels in [
    ("training", y_train), ("validation", y_val), ("test", y_test)
]:
    if np.unique(labels).size != 2:
        raise ValueError(
            f"{split_name} split has only one class. "
            "Try changing RANDOM_SEED or MAX_ROWS."
        )

# Feature filtering is fitted on training data only.
keep = []
for j in range(X_train_raw.shape[1]):
    finite_values = X_train_raw[np.isfinite(X_train_raw[:, j]), j]
    keep.append(
        finite_values.size > 0 and np.unique(finite_values).size > 1
    )
keep = np.asarray(keep, dtype=bool)
if not keep.any():
    raise ValueError("No usable non-constant features remain.")

feature_names = [
    name for name, retained in zip(feature_names_source, keep) if retained
]
X_train = X_train_raw[:, keep]
X_val = X_val_raw[:, keep]
X_test = X_test_raw[:, keep]

print(
    f"Split sizes — train: {len(y_train):,}; "
    f"validation: {len(y_val):,}; test: {len(y_test):,}"
)
print("Features retained:", feature_names)

# ---------------- CANDIDATE MODELS ----------------
candidates = [
    (
        "HistGradientBoosting",
        HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
    ),
    (
        "ExtraTrees",
        ExtraTreesClassifier(
            n_estimators=180,
            max_features=0.8,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    ),
    (
        "RandomForest",
        RandomForestClassifier(
            n_estimators=180,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    ),
]

comparison_rows = []
best_name = None
best_model = None
best_threshold = 0.5
best_validation_f2 = -1.0

print("\nTraining candidate models; model selection uses validation data only.")
for name, candidate in candidates:
    print(f"\nTraining {name}...")
    candidate.fit(X_train, y_train)
    val_prob = candidate.predict_proba(X_val)[:, 1]
    val_f2, threshold = choose_threshold(y_val, val_prob)
    val_pred = (val_prob >= threshold).astype(np.int8)
    val_precision = precision_score(y_val, val_pred, zero_division=0)
    val_recall = recall_score(y_val, val_pred, zero_division=0)
    val_pr_auc = average_precision_score(y_val, val_prob)

    comparison_rows.append(
        [name, val_f2, threshold, val_precision, val_recall, val_pr_auc]
    )
    print(
        f"Validation F2={val_f2:.4f}; precision={val_precision:.4f}; "
        f"recall={val_recall:.4f}; PR-AUC={val_pr_auc:.4f}; "
        f"threshold={threshold:.2f}"
    )

    if val_f2 > best_validation_f2:
        best_name = name
        best_model = candidate
        best_threshold = threshold
        best_validation_f2 = val_f2

# ---------------- OPTIONAL PROBABILITY CALIBRATION ----------------
# Calibrate selected estimator using only train data. If sklearn's installed
# version/API or data prevents calibration, retain raw probabilities and say so.
calibration_status = "Not applied"
try:
    calibrated_model = CalibratedClassifierCV(
        estimator=best_model,
        method="sigmoid",
        cv=3,
    )
    calibrated_model.fit(X_train, y_train)
    calibrated_val_prob = calibrated_model.predict_proba(X_val)[:, 1]
    calibrated_val_f2, calibrated_threshold = choose_threshold(
        y_val, calibrated_val_prob
    )
    raw_val_prob = best_model.predict_proba(X_val)[:, 1]
    raw_val_ap = average_precision_score(y_val, raw_val_prob)
    calibrated_val_ap = average_precision_score(y_val, calibrated_val_prob)

    # Keep calibration only if ranking/PR-AUC is not materially degraded.
    if calibrated_val_ap >= raw_val_ap * 0.98:
        best_model = calibrated_model
        best_threshold = calibrated_threshold
        calibration_status = "Sigmoid calibration fitted on training data"
    else:
        calibration_status = (
            "Calibration tested but not retained because validation PR-AUC "
            "degraded materially"
        )
except Exception as exc:
    calibration_status = f"Calibration skipped safely: {type(exc).__name__}"

# ---------------- FINAL HELD-OUT TEST ----------------
test_prob = best_model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(np.int8)
matrix = confusion_matrix(y_test, test_pred, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

metrics = {
    "selected_model": best_name,
    "calibration": calibration_status,
    "threshold_objective": THRESHOLD_OBJECTIVE,
    "decision_threshold": float(best_threshold),
    "accuracy": float(accuracy_score(y_test, test_pred)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
    "precision": float(precision_score(y_test, test_pred, zero_division=0)),
    "recall": float(recall_score(y_test, test_pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, test_pred, zero_division=0)),
    "f2_score": float(fbeta_score(y_test, test_pred, beta=2, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, test_prob)),
    "pr_auc_average_precision": float(average_precision_score(y_test, test_prob)),
    "brier_score": float(brier_score_loss(y_test, test_prob)),
    "test_rows": int(len(y_test)),
    "test_positive_cases": int(y_test.sum()),
    "test_positive_rate": float(y_test.mean()),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),
}

print("\nFINAL HELD-OUT TEST RESULTS")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(matrix)
print("\nClassification report:")
print(classification_report(y_test, test_pred, zero_division=0))

# ---------------- FEATURE IMPORTANCE ----------------
print("\nCalculating permutation feature importance...")
importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=3,
    random_state=RANDOM_SEED,
    scoring="average_precision",
    n_jobs=-1,
)
importance_rows = sorted(
    zip(feature_names, importance.importances_mean, importance.importances_std),
    key=lambda item: item[1],
    reverse=True,
)

# ---------------- SAVE REPORTS ----------------
write_csv(
    METRICS_FILE,
    ["metric", "value"],
    [[key, value] for key, value in metrics.items()],
)
write_csv(
    MATRIX_FILE,
    ["actual_class", "predicted_0", "predicted_1"],
    [["actual_0", int(tn), int(fp)], ["actual_1", int(fn), int(tp)]],
)
write_csv(
    IMPORTANCE_FILE,
    ["feature", "average_precision_drop_mean", "standard_deviation"],
    importance_rows,
)
write_csv(
    COMPARISON_FILE,
    ["model", "validation_f2", "threshold", "validation_precision",
     "validation_recall", "validation_pr_auc"],
    comparison_rows,
)

with REPORT_FILE.open("w", encoding="utf-8") as report:
    report.write("AI BANKRUPTCY EARLY WARNING — MODEL EVALUATION\n")
    report.write("=" * 58 + "\n\n")
    report.write("Target: insolvency in the following year\n")
    report.write("Split: company-grouped train / validation / untouched test\n")
    report.write(f"Selected model: {best_name}\n")
    report.write(f"Calibration: {calibration_status}\n\n")
    report.write("HELD-OUT TEST METRICS\n")
    for key, value in metrics.items():
        report.write(f"{key}: {value}\n")
    report.write("\nCONFUSION MATRIX [[TN, FP], [FN, TP]]\n")
    report.write(str(matrix) + "\n\n")
    report.write("CLASSIFICATION REPORT\n")
    report.write(classification_report(y_test, test_pred, zero_division=0))
    report.write("\nMODEL COMPARISON (VALIDATION ONLY)\n")
    for row in comparison_rows:
        report.write(str(row) + "\n")
    report.write("\nFEATURE IMPORTANCE (permutation PR-AUC decrease)\n")
    for name, mean, std in importance_rows:
        report.write(f"{name}: {mean:.6f} +/- {std:.6f}\n")
    report.write(
        "\nLIMITATIONS\n"
        "- One grouped holdout split; repeat across multiple seeds for stability.\n"
        "- This is not a fully time-forward external validation study.\n"
        "- Threshold was tuned for F2 on validation data; it is not universal.\n"
        "- Brier score is reported; calibration quality should be reviewed separately.\n"
        "- Check whether financial_costs and dashboard Interest_Expense are equivalent.\n"
        "- Educational/research screening only, not a bankruptcy determination.\n"
    )

# ---------------- XLSX / JSON / HTML / PDF REPORT EXPORTS ----------------
# Excel workbook with separate sheets for each report section.
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

workbook = Workbook()
summary_ws = workbook.active
summary_ws.title = "Summary"
summary_ws.append(["AI Bankruptcy Early Warning — Model Evaluation"])
summary_ws.append(["Target", "Insolvency in following year"])
summary_ws.append(["Selected model", best_name])
summary_ws.append(["Calibration", calibration_status])
summary_ws.append(["Decision threshold", best_threshold])
summary_ws.append([])
summary_ws.append(["Metric", "Value"])
for key, value in metrics.items():
    summary_ws.append([key, value])

matrix_ws = workbook.create_sheet("Confusion Matrix")
matrix_ws.append(["Actual class", "Predicted 0", "Predicted 1"])
matrix_ws.append(["Actual 0", int(tn), int(fp)])
matrix_ws.append(["Actual 1", int(fn), int(tp)])

importance_ws = workbook.create_sheet("Feature Importance")
importance_ws.append(["Feature", "AP decrease mean", "Standard deviation"])
for row in importance_rows:
    importance_ws.append(list(row))

comparison_ws = workbook.create_sheet("Model Comparison")
comparison_ws.append([
    "Model", "Validation F2", "Threshold", "Validation Precision",
    "Validation Recall", "Validation PR-AUC"
])
for row in comparison_rows:
    comparison_ws.append(list(row))

for ws in workbook.worksheets:
    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(wrap_text=True)
    for col in ws.columns:
        max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max(max_len + 3, 14), 48)
workbook.save(XLSX_FILE)

# Machine-readable JSON report.
json_payload = {
    "report_title": "AI Bankruptcy Early Warning — Model Evaluation",
    "target": "Insolvency_flag_next_year",
    "prediction_horizon_years": 1,
    "selected_model": best_name,
    "calibration_status": calibration_status,
    "metrics": metrics,
    "confusion_matrix": matrix.tolist(),
    "model_comparison_validation_only": [
        {
            "model": row[0], "validation_f2": row[1], "threshold": row[2],
            "validation_precision": row[3], "validation_recall": row[4],
            "validation_pr_auc": row[5]
        } for row in comparison_rows
    ],
    "feature_importance": [
        {"feature": name, "ap_decrease_mean": float(mean), "standard_deviation": float(std)}
        for name, mean, std in importance_rows
    ],
    "limitations": [
        "One grouped holdout split; repeat across seeds for stability.",
        "Not a fully time-forward external validation study.",
        "Threshold is tuned on validation data and is not universal.",
        "Check financial_costs versus dashboard Interest_Expense mapping.",
        "Educational/research screening only; not a bankruptcy determination."
    ]
}
with JSON_FILE.open("w", encoding="utf-8") as f:
    json.dump(json_payload, f, indent=2, ensure_ascii=False)

# HTML report for browser viewing / printing.
html_rows = "".join(
    f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in metrics.items()
)
importance_html = "".join(
    f"<tr><td>{name}</td><td>{mean:.6f}</td><td>{std:.6f}</td></tr>"
    for name, mean, std in importance_rows
)
HTML_FILE.write_text(f"""<!doctype html><html><head><meta charset='utf-8'>
<title>AI Bankruptcy Model Evaluation</title><style>
body{{font-family:Arial,sans-serif;margin:32px;color:#202938}}h1,h2{{color:#1f4e78}}
table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}td,th{{border:1px solid #ccd3dc;padding:8px;text-align:left}}
th{{background:#1f4e78;color:white}}.note{{background:#fff4d6;padding:12px}}
</style></head><body><h1>AI Bankruptcy Early Warning — Model Evaluation</h1>
<p><b>Selected model:</b> {best_name} | <b>Horizon:</b> 1 year | <b>Threshold:</b> {best_threshold:.2f}</p>
<h2>Held-out test metrics</h2><table><tr><th>Metric</th><th>Value</th></tr>{html_rows}</table>
<h2>Confusion matrix</h2><p>[[TN, FP], [FN, TP]] = {matrix.tolist()}</p>
<h2>Feature importance</h2><table><tr><th>Feature</th><th>AP decrease</th><th>Std. dev.</th></tr>{importance_html}</table>
<div class='note'><b>Limitations:</b> One grouped holdout split; not time-forward external validation; threshold is not universal; accounting feature mappings require verification. Educational screening only.</div>
</body></html>""", encoding="utf-8")

# PDF report using ReportLab Platypus.
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

styles = getSampleStyleSheet()
doc = SimpleDocTemplate(str(PDF_FILE), pagesize=A4, rightMargin=18*mm,
                        leftMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm)
story = [
    Paragraph("AI Bankruptcy Early Warning — Model Evaluation", styles["Title"]),
    Spacer(1, 8),
    Paragraph(f"Selected model: {best_name} | Prediction horizon: 1 year | Decision threshold: {best_threshold:.2f}", styles["BodyText"]),
    Spacer(1, 12),
    Paragraph("Held-out Test Metrics", styles["Heading2"]),
]
metric_data = [["Metric", "Value"]] + [[str(k), str(v)] for k, v in metrics.items()]
metric_table = Table(metric_data, repeatRows=1, colWidths=[85*mm, 85*mm])
metric_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1F4E78")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#EEF3F8")]),
    ("PADDING", (0,0), (-1,-1), 6),
]))
story.extend([metric_table, Spacer(1, 12), Paragraph("Confusion Matrix [[TN, FP], [FN, TP]]", styles["Heading2"]),
              Paragraph(str(matrix.tolist()), styles["BodyText"]), Spacer(1, 12),
              Paragraph("Feature Importance (Permutation AP Decrease)", styles["Heading2"])])
imp_data = [["Feature", "Mean", "Std. dev."]] + [[str(n), f"{m:.6f}", f"{sd:.6f}"] for n, m, sd in importance_rows]
imp_table = Table(imp_data, repeatRows=1, colWidths=[90*mm, 40*mm, 40*mm])
imp_table.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1F4E78")),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
    ("GRID", (0,0), (-1,-1), 0.4, colors.grey),
    ("PADDING", (0,0), (-1,-1), 5),
]))
story.extend([imp_table, Spacer(1, 12), Paragraph("Limitations", styles["Heading2"]),
               Paragraph("One grouped holdout split; not a fully time-forward external validation study. The decision threshold is tuned on validation data and is not universal. Confirm the financial_costs versus Interest_Expense mapping. Educational/research screening only; not a bankruptcy determination.", styles["BodyText"])])
doc.build(story)


# ---------------- EXTRA EXPORT FORMATS ----------------
# Markdown report.
md_lines = [
    "# AI Bankruptcy Early Warning — Model Evaluation",
    "",
    f"- Selected model: **{best_name}**",
    "- Prediction horizon: **1 year**",
    f"- Decision threshold: **{best_threshold:.4f}**",
    f"- Calibration: **{calibration_status}**",
    "",
    "## Held-out test metrics",
    "",
    "| Metric | Value |",
    "|---|---:|",
]
md_lines.extend(f"| {key} | {value} |" for key, value in metrics.items())
md_lines += [
    "",
    "## Confusion matrix",
    "",
    "`[[TN, FP], [FN, TP]]`",
    "",
    f"`{matrix.tolist()}`",
    "",
    "## Feature importance",
    "",
    "| Feature | AP decrease mean | Standard deviation |",
    "|---|---:|---:|",
]
md_lines.extend(
    f"| {name} | {mean:.6f} | {std:.6f} |"
    for name, mean, std in importance_rows
)
md_lines += [
    "",
    "## Limitations",
    "",
    "- One grouped holdout split; repeat across seeds for stability.",
    "- Not a fully time-forward external validation study.",
    "- Threshold is tuned on validation data and is not universal.",
    "- Verify the `financial_costs` versus dashboard `Interest_Expense` mapping.",
    "- Educational/research screening only; not a bankruptcy determination.",
]
MD_FILE.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

# TSV metrics file (opens cleanly in Excel and other spreadsheet tools).
with TSV_FILE.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["metric", "value"])
    writer.writerows([[key, value] for key, value in metrics.items()])

# Structured XML report.
import xml.etree.ElementTree as ET
root = ET.Element("model_evaluation")
ET.SubElement(root, "selected_model").text = str(best_name)
ET.SubElement(root, "prediction_horizon_years").text = "1"
ET.SubElement(root, "decision_threshold").text = str(best_threshold)
ET.SubElement(root, "calibration_status").text = str(calibration_status)
metrics_node = ET.SubElement(root, "metrics")
for key, value in metrics.items():
    ET.SubElement(metrics_node, "metric", name=str(key)).text = str(value)
cm_node = ET.SubElement(root, "confusion_matrix")
for row in matrix.tolist():
    row_node = ET.SubElement(cm_node, "row")
    for value in row:
        ET.SubElement(row_node, "value").text = str(value)
ET.indent(root, space="  ")
ET.ElementTree(root).write(XML_FILE, encoding="utf-8", xml_declaration=True)

# Rich Text Format report (no additional package required).
def rtf_escape(value):
    value = str(value)
    value = value.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")
    return value.replace("\n", r"\line ")

rtf_parts = [
    r"{\rtf1\ansi\deff0{\fonttbl{\f0 Arial;}}\f0\fs22",
    r"\b AI Bankruptcy Early Warning — Model Evaluation\b0\par",
    r"\par",
    rtf_escape(f"Selected model: {best_name}") + r"\par",
    rtf_escape("Prediction horizon: 1 year") + r"\par",
    rtf_escape(f"Decision threshold: {best_threshold:.4f}") + r"\par",
    rtf_escape(f"Calibration: {calibration_status}") + r"\par",
    r"\par\b Held-out test metrics\b0\par",
]
rtf_parts.extend(rtf_escape(f"{key}: {value}") + r"\par" for key, value in metrics.items())
rtf_parts += [r"\par\b Confusion matrix [ [TN, FP], [FN, TP] ]\b0\par",
              rtf_escape(matrix.tolist()) + r"\par",
              r"\par\b Feature importance\b0\par"]
rtf_parts.extend(
    rtf_escape(f"{name}: {mean:.6f} +/- {std:.6f}") + r"\par"
    for name, mean, std in importance_rows
)
rtf_parts += [
    r"\par\b Limitations\b0\par",
    rtf_escape("One grouped holdout split; not time-forward external validation. "
               "Threshold is not universal. Verify financial_costs versus "
               "Interest_Expense mapping. Educational/research screening only.")
]
rtf_parts.append("}")
RTF_FILE.write_text("\n".join(rtf_parts), encoding="utf-8")

# Word DOCX report. If python-docx is unavailable, other formats still export.
try:
    from docx import Document
    from docx.shared import Inches

    word = Document()
    word.add_heading("AI Bankruptcy Early Warning — Model Evaluation", 0)
    word.add_paragraph(f"Selected model: {best_name}")
    word.add_paragraph("Prediction horizon: 1 year")
    word.add_paragraph(f"Decision threshold: {best_threshold:.4f}")
    word.add_paragraph(f"Calibration: {calibration_status}")
    word.add_heading("Held-out test metrics", level=1)
    table = word.add_table(rows=1, cols=2)
    table.style = "Light Shading Accent 1"
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Value"
    for key, value in metrics.items():
        cells = table.add_row().cells
        cells[0].text = str(key)
        cells[1].text = str(value)
    word.add_heading("Confusion matrix [[TN, FP], [FN, TP]]", level=1)
    word.add_paragraph(str(matrix.tolist()))
    word.add_heading("Feature importance", level=1)
    imp_table = word.add_table(rows=1, cols=3)
    imp_table.style = "Light Shading Accent 1"
    for cell, label in zip(imp_table.rows[0].cells, ["Feature", "AP decrease mean", "Std. deviation"]):
        cell.text = label
    for name, mean, std in importance_rows:
        cells = imp_table.add_row().cells
        cells[0].text = str(name)
        cells[1].text = f"{mean:.6f}"
        cells[2].text = f"{std:.6f}"
    word.add_heading("Limitations", level=1)
    word.add_paragraph(
        "One grouped holdout split; not a fully time-forward external validation "
        "study. The threshold is not universal. Verify the financial_costs versus "
        "Interest_Expense mapping. Educational/research screening only."
    )
    word.save(DOCX_FILE)
except ImportError:
    print("DOCX export skipped: install python-docx to enable it.")

joblib.dump(
    {
        "model": best_model,
        "features": feature_names,
        "target": "Insolvency_flag_next_year",
        "prediction_horizon": 1,
        "decision_threshold": float(best_threshold),
        "selected_model": best_name,
        "calibration_status": calibration_status,
        "metrics": metrics,
        "model_parameters": best_model.get_params(),
    },
    MODEL_FILE,
)

print("\nSUCCESS — OUTPUT FILES SAVED")
for output in [
    MODEL_FILE, REPORT_FILE, METRICS_FILE, MATRIX_FILE,
    IMPORTANCE_FILE, COMPARISON_FILE, JSON_FILE, XLSX_FILE, PDF_FILE, HTML_FILE,
    MD_FILE, XML_FILE, TSV_FILE, RTF_FILE, DOCX_FILE,
]:
    print(output)

print("\nNext task: update app.py to use saved decision_threshold.")
