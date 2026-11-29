import csv

import io

import html

import json

import re

import xml.etree.ElementTree as ET

from pathlib import Path

import subprocess
import shutil

import tempfile

from pathlib import Path

import fitz

from PIL import Image

import io



import numpy as np

import streamlit as st

import plotly.graph_objects as go

from openpyxl import load_workbook

from sklearn.ensemble import IsolationForest

from sklearn.preprocessing import StandardScaler

import joblib



from financial_analysis import add_financial_metrics, get_latest_interpretations

from risk_engine import assess_all_years, risk_band

from recommendations import build_recommendations

from altman_model import calculate_altman_z_score

from ai_assistant import answer_question, extract_financial_records

from io import BytesIO



TESSERACT_EXE = shutil.which("tesseract") or "tesseract"  # Install Tesseract and add it to PATH for OCR.





def run_ocr(image, lang="eng"):

    image_path = None



    try:

        with tempfile.NamedTemporaryFile(

            suffix=".png",

            delete=False

        ) as temp:

            image_path = temp.name



        image.save(image_path, format="PNG")



        result = subprocess.run(

            [TESSERACT_EXE, image_path, "stdout", "-l", lang],

            capture_output=True,

            text=True,

            encoding="utf-8",

            errors="replace",

            check=True

        )



        return result.stdout



    finally:

        if image_path and Path(image_path).exists():

            Path(image_path).unlink()



def show_html_table(rows):

    if not rows:

        st.info("No data available.")

        return



    headers = list(rows[0].keys())



    table = "| " + " | ".join(headers) + " |\n"

    table += "| " + " | ".join(["---"] * len(headers)) + " |\n"



    for row in rows:

        values = [str(row.get(header, "")) for header in headers]

        table += "| " + " | ".join(values) + " |\n"



    st.markdown(table)



APP_DIR = Path(__file__).resolve().parent

SAMPLE_CSV = APP_DIR / "sample_data" / "sample_company_financials.csv"

BANKRUPTCY_MODEL_FILE = APP_DIR / "bankruptcy_model.joblib"





def predict_next_year_bankruptcy(latest_record):

    """Run the saved one-year model using the same named features used in training."""

    if not BANKRUPTCY_MODEL_FILE.exists():

        return None, "Trained model file not found: bankruptcy_model.joblib"



    try:

        saved = joblib.load(BANKRUPTCY_MODEL_FILE)

        model = saved["model"]

        trained_features = saved["features"]



        # These calculations must match the feature definitions used in train_model.py.

        total_assets = float(latest_record["Total_Assets"])

        revenue = float(latest_record["Revenue"])

        current_assets = float(latest_record["Current_Assets"])

        current_liabilities = float(latest_record["Current_Liabilities"])

        total_liabilities = float(latest_record["Total_Liabilities"])

        net_income = float(latest_record["Net_Income"])

        ebit = float(latest_record["EBIT"])

        interest_expense = float(latest_record["Interest_Expense"])



        if total_assets <= 0 or revenue <= 0 or current_liabilities <= 0:

            return None, "Cannot calculate model features: assets, revenue and current liabilities must be positive."

        if interest_expense == 0:

            return None, "Cannot calculate EBIT / financial costs because Interest_Expense is zero."



        feature_values = {

            "current_assets/short_term_liabilities": current_assets / current_liabilities,

            "total_liabilities/total_assets": total_liabilities / total_assets,

            "net_profit/total_operating_revenue": net_income / revenue,

            "net_profit/total_assets": net_income / total_assets,

            # The dashboard has Interest_Expense; training uses financial_costs.

            # This proxy is valid only if those fields represent the same cost measure.

            "ebit/financial_costs": ebit / interest_expense,

            "ebit/total_assets": ebit / total_assets,

            "working_capital/total_assets": (current_assets - current_liabilities) / total_assets,

        }



        normalized_values = []

        for feature in trained_features:

            key = feature.strip().lower()

            if key not in feature_values:

                return None, f"The saved model expects an unsupported feature: {feature}"

            value = feature_values[key]

            if not np.isfinite(value):

                return None, f"Feature {feature} could not be calculated."

            normalized_values.append(value)



        X_live = np.asarray([normalized_values], dtype=np.float32)

        probability = float(model.predict_proba(X_live)[0][1])



        # Use the threshold selected during validation and saved with the model.

        # Fall back to 0.50 only for older model files without this setting.

        decision_threshold = float(saved.get("decision_threshold", 0.50))

        predicted_class = int(probability >= decision_threshold)



        return {

            "predicted_class": predicted_class,

            "score": probability,

            "decision_threshold": decision_threshold,

            "selected_model": saved.get("selected_model", "Saved ML model"),

            "features": dict(zip(trained_features, normalized_values)),

        }, None

    except Exception as exc:

        return None, f"Model prediction could not be calculated: {exc}"



st.set_page_config(

    page_title="AI Bankruptcy Early Warning System",

    page_icon="🚨",

    layout="wide",

)





st.title("🚨 AI Bankruptcy Early Warning System")

st.caption("Company financial distress screening and early-warning dashboard")



st.warning(

    "Educational prototype only. This system flags financial warning indicators; "

    "it does not establish that a company will go bankrupt. Do not use it alone "

    "for lending, investment, audit, insolvency, or legal decisions."

)



REQUIRED_COLUMNS = [

    "Year", "Revenue", "EBIT", "Net_Income", "Total_Assets",

    "Current_Assets", "Current_Liabilities", "Total_Liabilities",

    "Total_Equity", "Retained_Earnings", "Operating_Cash_Flow",

    "Interest_Expense",

]



NUMERIC_COLUMNS = [c for c in REQUIRED_COLUMNS if c != "Year"]





def _decode_text(raw_bytes):

    """Decode common text encodings without silently dropping characters."""

    for encoding in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):

        try:

            return raw_bytes.decode(encoding)

        except UnicodeDecodeError:

            continue

    raise ValueError("Could not decode this text file. Save it as UTF-8 and try again.")





def _rows_to_records(rows):

    """Convert a 2D row array (first row = column headers) to dictionaries."""

    rows = [list(row) for row in rows if row and any(v is not None and str(v).strip() for v in row)]

    if len(rows) < 2:

        return []

    headers = [str(value).strip() if value is not None else "" for value in rows[0]]

    records = []

    for row in rows[1:]:

        record = {}

        for index, header in enumerate(headers):

            if header:

                record[header] = row[index] if index < len(row) else None

        if any(value is not None and str(value).strip() for value in record.values()):

            records.append(record)

    return records





def _parse_delimited_text(text):

    """Parse CSV/TSV/semicolon/pipe-delimited text from TXT, PDF or DOCX."""

    lines = [line for line in text.splitlines() if line.strip()]

    if len(lines) < 2:

        return []



    sample = "\n".join(lines[:20])

    try:

        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")

        rows = list(csv.reader(io.StringIO(text), dialect))

        parsed = _rows_to_records(rows)

        if parsed:

            return parsed

    except csv.Error:

        pass



    # PDF/DOCX text extraction often leaves aligned columns separated by spaces.

    whitespace_rows = []

    for line in lines:

        parts = re.split(r"\s{2,}", line.strip())

        if len(parts) >= 2:

            whitespace_rows.append(parts)

    return _rows_to_records(whitespace_rows)





def read_csv_bytes(raw_bytes):

    text = _decode_text(raw_bytes)

    reader = csv.DictReader(io.StringIO(text))

    return list(reader)





def read_xlsx_bytes(raw_bytes):

    workbook = load_workbook(io.BytesIO(raw_bytes), data_only=True, read_only=True)

    try:

        sheet = workbook.active

        return _rows_to_records(sheet.iter_rows(values_only=True))

    finally:

        workbook.close()





def read_xls_bytes(raw_bytes):

    try:

        import xlrd

    except ImportError as exc:

        raise ValueError("For legacy .xls files, install the reader with: python -m pip install xlrd") from exc

    workbook = xlrd.open_workbook(file_contents=raw_bytes)

    sheet = workbook.sheet_by_index(0)

    rows = [[sheet.cell_value(r, c) for c in range(sheet.ncols)] for r in range(sheet.nrows)]

    return _rows_to_records(rows)





def read_json_bytes(raw_bytes):

    data = json.loads(_decode_text(raw_bytes))

    if isinstance(data, dict):

        # Common wrapper names used for exported financial datasets.

        for key in ("records", "data", "financials", "financial_data", "annual_data", "years"):

            if isinstance(data.get(key), list):

                data = data[key]

                break

        else:

            # A single financial-year record may be stored as one JSON object.

            data = [data]

    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):

        raise ValueError("JSON must contain a list of financial-year objects, or one financial-year object.")

    return data





def read_xml_bytes(raw_bytes):

    root = ET.fromstring(raw_bytes)



    # Look for repeated row elements, e.g. \<row>\<Year>...\</Year>...\</row>.

    best_rows = []

    for parent in root.iter():

        children = list(parent)

        row_nodes = [node for node in children if list(node)]

        if len(row_nodes) > len(best_rows):

            best_rows = row_nodes



    if best_rows:

        records = []

        for node in best_rows:

            record = {}

            for child in list(node):

                record[child.tag.split("}")[-1]] = child.text.strip() if child.text else ""

            if record:

                records.append(record)

        return records



    # Also accept a single record whose direct children are its fields.

    single = {child.tag.split("}")[-1]: (child.text.strip() if child.text else "") for child in list(root)}

    return [single] if single else []





def read_docx_bytes(raw_bytes):

    try:

        from docx import Document

    except ImportError as exc:

        raise ValueError("For Word .docx files, install: python -m pip install python-docx") from exc



    document = Document(io.BytesIO(raw_bytes))

    # Financial statements are best imported as a Word table with headers in row 1.

    for table in document.tables:

        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]

        records = _rows_to_records(rows)

        if records:

            return records



    paragraph_text = "\n".join(paragraph.text for paragraph in document.paragraphs)

    records = _parse_delimited_text(paragraph_text)

    if not records:

        raise ValueError("No readable financial table found in the DOCX. Put the data in a table with column headers in the first row.")

    return records





def read_pdf_bytes(raw_bytes):

    try:

        import pdfplumber

    except ImportError as exc:

        raise ValueError("For PDF files, install the reader with: python -m pip install pdfplumber") from exc



    table_records = []

    extracted_text = []

    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:



        for page in pdf.pages:

            extracted_text.append(page.extract_text() or "")



            words = page.extract_words()

            if words:

                extracted_text.append(

                    " ".join(word["text"] for word in words)

                )



            for table in (page.extract_tables() or []):

                records = _rows_to_records(table)

                if records:

                    table_records.extend(records)





    if table_records:

        canonical = _canonicalize_record_keys(table_records)

        if canonical and all(all(column in row for column in REQUIRED_COLUMNS) for row in canonical):

            return canonical



    # Annual reports commonly place years across columns and line items down rows.

    all_tables = []

    with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:

        for page in pdf.pages:

            all_tables.extend(page.extract_tables() or [])

    year_oriented = _records_from_year_oriented_tables(all_tables)

    if year_oriented:

        return year_oriented



    # Fallback for text-based PDFs where columns are delimited in extracted text.

    records = _parse_delimited_text("\n".join(extracted_text))

    if not records:

        raise ValueError("No readable financial table found in this PDF. Scanned/image-only PDFs are not supported; use a text-based PDF or CSV/Excel.")

    return records





def read_txt_bytes(raw_bytes):

    records = _parse_delimited_text(_decode_text(raw_bytes))

    if not records:

        raise ValueError("TXT must contain a delimited table (CSV, tab, semicolon or pipe) with column headers in the first row.")

    return records





def parse_uploaded_file(file_name, raw_bytes):

    extension = Path(file_name).suffix.lower()

    readers = {

        ".csv": read_csv_bytes,

        ".xlsx": read_xlsx_bytes,

        ".xls": read_xls_bytes,

        ".json": read_json_bytes,

        ".xml": read_xml_bytes,

        ".docx": read_docx_bytes,

        ".pdf": read_pdf_bytes,

        ".txt": read_txt_bytes,

    }

    if extension not in readers:

        raise ValueError(f"Unsupported file type: {extension or 'unknown'}")

    return readers[extension](raw_bytes)





def decode_text(raw_bytes):

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):

        try:

            return raw_bytes.decode(encoding)

        except UnicodeDecodeError:

            continue



    return raw_bytes.decode("utf-8", errors="replace")





def extract_document_text(file_name, raw_bytes):

    """Extract readable text from supported documents."""



    extension = Path(file_name).suffix.lower()



    if extension == ".pdf":

        import pdfplumber



        pages_text = []



        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:

            for page in pdf.pages:

                text = page.extract_text() or ""

                pages_text.append(text)



                tables = page.extract_tables() or []

                for table in tables:

                    for row in table:

                        pages_text.append(

                            " | ".join(

                                str(cell or "") for cell in row

                            )

                        )



        result = "\n".join(pages_text)



    elif extension == ".docx":

        from docx import Document



        doc = Document(io.BytesIO(raw_bytes))

        parts = [p.text for p in doc.paragraphs]



        for table in doc.tables:

            for row in table.rows:

                parts.append(" | ".join(

                    cell.text for cell in row.cells

                ))



        result = "\n".join(parts)



    elif extension in [".xlsx", ".xlsm"]:

        workbook = load_workbook(

            io.BytesIO(raw_bytes),

            read_only=True,

            data_only=True

        )



        parts = []

        for sheet in workbook.worksheets:

            parts.append(f"SHEET: {sheet.title}")

            for row in sheet.iter_rows(values_only=True):

                parts.append(" | ".join(

                    str(value) if value is not None else ""

                    for value in row

                ))



        result = "\n".join(parts)

        workbook.close()



    elif extension == ".csv":

        result = decode_text(raw_bytes)



    elif extension == ".txt":

        result = decode_text(raw_bytes)



    elif extension == ".json":

        data = json.loads(decode_text(raw_bytes))

        result = json.dumps(data, indent=2, ensure_ascii=False)



    elif extension == ".xml":

        root = ET.fromstring(raw_bytes)

        result = "\n".join(root.itertext())



    else:

        raise ValueError(

            f"Unsupported document format: {extension}"

        )



    if not result.strip():

        raise ValueError(

            "No readable text found. Scanned PDFs need OCR."

        )



    return result[:100000]









# Map common annual-report headings to the dashboard's canonical field names.

COLUMN_ALIASES = {

    "Year": {"financial year", "fiscal year", "reporting year", "fy"},

    "Revenue": {"revenue from operations", "total revenue", "turnover", "sales", "net sales"},

    "EBIT": {"operating profit", "profit from operations", "earnings before interest and tax"},

    "Net_Income": {"net income", "profit after tax", "pat", "profit for the year", "profit for the period", "net profit"},

    "Total_Assets": {"assets total"},

    "Current_Assets": {"total current assets"},

    "Current_Liabilities": {"total current liabilities"},

    "Total_Liabilities": {"liabilities total"},

    "Total_Equity": {"total equity and liabilities less liabilities", "equity attributable to owners"},

    "Retained_Earnings": {"retained earnings", "retained profits"},

    "Operating_Cash_Flow": {"cash flow from operating activities", "net cash from operating activities"},

    "Interest_Expense": {"finance costs", "finance cost", "interest and finance costs"},

}



def _clean_label(value):

    value = str(value or "").strip().lower()

    value = re.sub(r"\([^)]*\)", " ", value)

    value = re.sub(r"[^a-z0-9]+", " ", value)

    return re.sub(r"\s+", " ", value).strip()



_ALIAS_LOOKUP = {}

for canonical, aliases in COLUMN_ALIASES.items():

    _ALIAS_LOOKUP[_clean_label(canonical)] = canonical

    for alias in aliases:

        _ALIAS_LOOKUP[_clean_label(alias)] = canonical



def _canonicalize_record_keys(records):

    mapped = []

    for record in records:

        new_record = {}

        for key, value in record.items():

            canonical = _ALIAS_LOOKUP.get(_clean_label(key))

            if canonical and canonical not in new_record:

                new_record[canonical] = value

            elif canonical is None:

                new_record[str(key).strip()] = value

        mapped.append(new_record)

    return mapped



def _number_from_cell(value):

    if value is None:

        return None

    text = str(value).strip().replace(",", "").replace("₹", "").replace("$", "")

    if not text or text in {"-", "—", "–", "NA", "N/A"}:

        return None

    negative = text.startswith("(") and text.endswith(")")

    match = re.search(r"-?\d+(?:\.\d+)?", text.strip("() "))

    if not match:

        return None

    number = float(match.group())

    return -abs(number) if negative else number



def _records_from_year_oriented_tables(tables):

    """Read statement tables where row 1 contains years and column 1 contains labels."""

    by_year = {}

    for table in tables:

        if not table:

            continue

        for header_index, row in enumerate(table[:8]):

            year_positions = {}

            for col_index, cell in enumerate(row or []):

                match = re.search(r"20\d{2}", str(cell or ""))

                if match:

                    year_positions[col_index] = int(match.group())

            if len(year_positions) < 2:

                continue

            for data_row in table[header_index + 1:]:

                if not data_row:

                    continue

                label = _clean_label(data_row[0])

                canonical = _ALIAS_LOOKUP.get(label)

                if canonical is None:

                    continue

                for col_index, year in year_positions.items():

                    if col_index < len(data_row):

                        value = _number_from_cell(data_row[col_index])

                        if value is not None:

                            by_year.setdefault(year, {"Year": year})

                            by_year[year].setdefault(canonical, value)

    return [by_year[y] for y in sorted(by_year)]



def _finish_import(records):

    records = _canonicalize_record_keys(records)

    # Derive EBIT only when PBT and finance costs are explicitly present.

    for record in records:

        if "EBIT" not in record and record.get("Profit_Before_Tax") not in (None, "") and record.get("Interest_Expense") not in (None, ""):

            pbt = _number_from_cell(record["Profit_Before_Tax"])

            finance = _number_from_cell(record["Interest_Expense"])

            if pbt is not None and finance is not None:

                record["EBIT"] = pbt + finance

    return records



def normalize_records(records):

    if not records:

        raise ValueError("The file contains no data rows.")

    missing = [c for c in REQUIRED_COLUMNS if c not in records[0]]

    if missing:

        raise ValueError("Missing required columns: " + ", ".join(missing))



    clean = []

    for line_no, record in enumerate(records, start=2):

        item = {}

        try:

            year_raw = str(record["Year"]).strip().upper().replace(" ", "")
            # Accept 2020, FY25, FY2025 and 2024-25; ranges use ending year.
            year_match = re.fullmatch(
                r"(?:FY)?(20\d{2}|\d{2})(?:[-/](?:FY)?(20\d{2}|\d{2}))?",
                year_raw
            )
            if not year_match:
                raise ValueError(f"Unrecognized financial year: {record['Year']}")
            year_token = year_match.group(2) or year_match.group(1)
            year_value = int(year_token)
            if year_value < 100:
                year_value += 2000 if year_value <= 69 else 1900
            item["Year"] = year_value

            for col in NUMERIC_COLUMNS:

                value = record[col]

                if value is None or str(value).strip() == "":

                    raise ValueError(f"Blank value in {col}")

                item[col] = float(str(value).replace(",", "").replace("₹", "").strip())

        except Exception as exc:

            raise ValueError(f"Invalid value on data row {line_no}: {exc}") from exc



        if item["Total_Assets"] <= 0:

            raise ValueError(f"Total_Assets must be greater than zero (row {line_no}).")

        if item["Revenue"] < 0 or item["Current_Assets"] < 0 or item["Current_Liabilities"] < 0:

            raise ValueError(f"Revenue and current asset/liability values cannot be negative (row {line_no}).")

        clean.append(item)



    clean.sort(key=lambda x: x["Year"])

    years = [r["Year"] for r in clean]

    if len(years) != len(set(years)):

        raise ValueError("Duplicate financial years found. Keep one annual record per year.")

    if len(clean) < 3:

        raise ValueError("Please provide at least 3 years of annual financial data.")

    return clean





def load_sample():

    with SAMPLE_CSV.open("r", encoding="utf-8-sig", newline="") as f:

        return normalize_records(list(csv.DictReader(f)))





with st.sidebar:

    st.header("Company data")

    company_name = st.text_input("Company name", value="Sample Manufacturing Ltd.")

    uploaded = st.file_uploader(
        "Upload company financial data or annual report",
        type=["csv", "xlsx", "xls", "xlsm", "pdf", "docx", "txt", "json", "xml"],
        help="Use this single uploader for structured files and annual reports.",
        key="company_document_upload",
    )

    st.caption("Single uploader: CSV, Excel, PDF, Word, TXT, JSON and XML.")

    if uploaded is not None and Path(uploaded.name).suffix.lower() == ".pdf":
        if st.button("Extract Financial Data with AI", key="sidebar_extract_financial_data", use_container_width=True):
            try:
                with st.spinner("Reading report and extracting financial statements..."):
                    document_text = extract_document_text(uploaded.name, uploaded.getvalue())
                    extracted_records, extraction_error = extract_financial_records(document_text)

                if extraction_error:
                    st.error(extraction_error)
                else:
                    validated_records = normalize_records(_finish_import(extracted_records))
                    st.session_state["ai_extracted_records"] = validated_records
                    st.session_state["ai_extracted_filename"] = uploaded.name
                    st.success(f"Extracted and validated {len(validated_records)} annual records.")
                    st.rerun()
            except Exception as extraction_exception:
                st.error(f"Extraction failed: {extraction_exception}")


    st.caption("Use one currency consistently. Enter numeric values without currency symbols.")

    st.markdown("---")

    st.markdown("**Required columns**")

    st.code(", ".join(REQUIRED_COLUMNS), language="text")

    st.caption("Common annual-report labels are auto-mapped where unambiguous. At least 3 annual rows and all 12 required fields are still needed.")

    st.markdown("**Need a template?**")

    st.download_button(

        "Download CSV template",

        SAMPLE_CSV.read_bytes(),

        file_name="company_financial_data_template.csv",

        mime="text/csv",

    )



# Load data for the dashboard. AI-extracted records take priority after the user

# presses the extraction button; otherwise use a structured CSV/Excel upload or sample data.

try:
    current_upload_name = uploaded.name if uploaded is not None else None
    saved_upload_name = st.session_state.get("ai_extracted_filename")
    ai_records = st.session_state.get("ai_extracted_records")

    if uploaded is not None and ai_records and saved_upload_name == current_upload_name:
        records = normalize_records(_finish_import(ai_records))
        st.success("Dashboard is using financial records extracted from the uploaded document.")
    elif uploaded is not None and Path(uploaded.name).suffix.lower() in {".csv", ".xlsx", ".xls", ".xlsm", ".json", ".xml", ".txt"}:
        parsed = _finish_import(parse_uploaded_file(uploaded.name, uploaded.getvalue()))
        records = normalize_records(parsed)
    elif uploaded is not None:
        records = load_sample()
        st.info("Annual report uploaded. Click Extract Financial Data with AI below to load its figures into the dashboard.")
    else:
        records = load_sample()
        st.info("Showing included sample data. Upload a company file using the single uploader in the sidebar.")
except Exception as exc:
    st.warning(f"Could not load the uploaded financial data: {exc}. Showing sample data instead.")
    records = load_sample()


metrics_rows = add_financial_metrics(records)

risk_rows = assess_all_years(metrics_rows)

latest = risk_rows[-1]

try:

    altman_result = calculate_altman_z_score(latest)

except (ValueError, KeyError, TypeError, ZeroDivisionError) as e:

    altman_result = None

    st.warning(f"Altman Z-Score unavailable: {e}")

latest_level = risk_band(latest["risk_points"])



st.subheader(f"Financial distress overview — {company_name or 'Company'}")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest warning score", f'{latest["risk_points"]}/100')

c2.metric("Risk category", latest_level)

c3.metric("Latest net income", f'₹{latest["Net_Income"]:,.0f}')

c4.metric("Latest reporting year", str(latest["Year"]))

st.divider()

st.subheader("AI model — next-year insolvency screening")

ml_prediction, ml_error = predict_next_year_bankruptcy(records[-1])

if ml_prediction is not None:

    score_pct = ml_prediction["score"] * 100

    result_col1, result_col2, result_col3, result_col4 = st.columns(4)

    result_col1.metric("Model output", "Insolvency flagged" if ml_prediction["predicted_class"] == 1 else "No insolvency flag")

    result_col2.metric("Model score", f"{score_pct:.1f}%")

    result_col3.metric("Decision threshold", f'{ml_prediction["decision_threshold"]:.2f}')

    result_col4.metric("Prediction horizon", "Next 1 year")

    if ml_prediction["predicted_class"] == 1:

        st.error("The model classified this financial year as positive for next-year insolvency risk. This is a screening signal, not a confirmed outcome.")

    else:

        st.success("The model did not classify this financial year as positive for next-year insolvency risk. This does not guarantee safety.")

    st.caption("The score is the model's estimated next-year insolvency score. Sigmoid calibration was fitted during training, but this score has not been independently validated as a real-world bankruptcy probability. The model was trained on a separate global dataset; results depend on matching definitions and data quality.")

    st.caption(f'The saved validation-selected decision threshold is {ml_prediction["decision_threshold"]:.2f}. A score at or above this threshold is flagged. This threshold is specific to the training/validation setup and may produce false alarms.')

    st.caption("Feature compatibility warning: the training dataset uses 'financial_costs', while this dashboard supplies 'Interest_Expense' as its proxy for that ratio. Confirm these represent the same accounting measure before relying on the output.")

else:

    st.warning(ml_error or "AI prediction is unavailable.")



st.subheader("Altman Z-Score Bankruptcy Assessment")



if altman_result is not None:

    st.metric(

        "Altman Z-Score",

        altman_result["Z_Score"]

    )



    st.info(

        f"Risk Classification: {altman_result['Category']}"

    )



    st.write("Altman Model Components:")

    st.write("Model Components:")

    component_cols = st.columns(5)



    for col, key in zip(component_cols, ["X1", "X2", "X3", "X4", "X5"]):

         col.metric(key, f"{altman_result[key]:.3f}")

else:

    st.warning("Altman Z-Score could not be calculated.")

    st.caption("Higher warning score means more rule-based warning indicators were triggered. It is not a probability of bankruptcy.")



st.subheader("1. Financial performance trends")

years = [r["Year"] for r in risk_rows]

fig1 = go.Figure()

fig1.add_trace(go.Scatter(x=years, y=[r["Revenue"] for r in risk_rows], mode="lines+markers", name="Revenue"))

fig1.add_trace(go.Scatter(x=years, y=[r["Net_Income"] for r in risk_rows], mode="lines+markers", name="Net income"))

fig1.update_layout(title="Revenue and net income", xaxis_title="Year", yaxis_title="Amount", hovermode="x unified")

st.plotly_chart(fig1, use_container_width=True)



fig2 = go.Figure()

fig2.add_trace(go.Scatter(x=years, y=[r["Current_Ratio"] for r in risk_rows], mode="lines+markers", name="Current ratio"))

fig2.add_trace(go.Scatter(x=years, y=[r["Debt_to_Assets"] for r in risk_rows], mode="lines+markers", name="Debt-to-assets"))

fig2.update_layout(title="Liquidity and leverage indicators", xaxis_title="Year", yaxis_title="Ratio", hovermode="x unified")

st.plotly_chart(fig2, use_container_width=True)



st.subheader("2. Latest financial ratios")

interpretations = get_latest_interpretations(latest)

ratio_rows = []

for name, value, meaning in interpretations:

    ratio_rows.append({"Indicator": name, "Latest value": "N/A" if value is None else f"{value:.3f}", "What it indicates": meaning})



show_html_table(ratio_rows)

st.subheader("3. Early-warning findings")

if latest["warnings"]:

    for warning in latest["warnings"]:

        st.error(warning)

else:

    st.success("No warning was triggered by the current screening rules. This does not guarantee financial safety.")



st.subheader("4. Machine-learning unusual-year screening")

feature_names = ["Revenue", "EBIT", "Net_Income", "Current_Ratio", "Debt_to_Assets", "Operating_Cash_Flow", "Interest_Coverage"]

feature_matrix = []

for row in risk_rows:

    vals = []

    for key in feature_names:

        value = row.get(key)

        vals.append(0.0 if value is None or not np.isfinite(value) else float(value))

    feature_matrix.append(vals)



if len(feature_matrix) >= 5:

    scaled = StandardScaler().fit_transform(np.asarray(feature_matrix, dtype=float))

    model = IsolationForest(contamination=0.2, random_state=42)

    predictions = model.fit_predict(scaled)

    ml_rows = []

    for row, pred in zip(risk_rows, predictions):

        ml_rows.append({

            "Year": row["Year"],

            "Rule-based category": risk_band(row["risk_points"]),

            "Warning score": row["risk_points"],

            "ML pattern flag": "Unusual — review" if pred == -1 else "Within observed pattern",

        })

    show_html_table(ml_rows)

    st.caption("Isolation Forest identifies years that differ from this company's own historical pattern. It does not classify bankruptcy or prove fraud.")

else:

    st.info("At least 5 annual observations are required for the machine-learning unusual-year screen.")



st.subheader("5. Recommended follow-up actions")

actions = build_recommendations(latest)

for action in actions:

    st.write("• " + action)



st.subheader("6. Year-by-year screening results")

table_rows = []

for row in risk_rows:

    table_rows.append({

        "Year": row["Year"],

        "Revenue": f'₹{row["Revenue"]:,.0f}',

        "Net income": f'₹{row["Net_Income"]:,.0f}',

        "Current ratio": "N/A" if row["Current_Ratio"] is None else f'{row["Current_Ratio"]:.2f}',

        "Debt / assets": "N/A" if row["Debt_to_Assets"] is None else f'{row["Debt_to_Assets"]:.1%}',

        "Warning score": row["risk_points"],

        "Risk category": risk_band(row["risk_points"]),

    })

show_html_table(table_rows)



report_buffer = io.StringIO()

fieldnames = [

    "Year", "Revenue", "Net_Income", "Current_Ratio", "Debt_to_Assets",

    "Net_Profit_Margin", "ROA", "Interest_Coverage", "Operating_Cash_Flow",

    "risk_points", "risk_category", "warnings",

]

writer = csv.DictWriter(report_buffer, fieldnames=fieldnames)

writer.writeheader()

for row in risk_rows:

    out = {k: row.get(k) for k in fieldnames if k != "risk_category" and k != "warnings"}

    out["risk_category"] = risk_band(row["risk_points"])

    out["warnings"] = " | ".join(row["warnings"])

    writer.writerow(out)



st.download_button(

    "Download financial early-warning report (CSV)",

    report_buffer.getvalue().encode("utf-8"),

    file_name="bankruptcy_early_warning_report.csv",

    mime="text/csv",

)



with st.expander("View raw uploaded data"):

    show_html_table(records)



st.caption(

    "Model limitations: warning thresholds are illustrative and not universal. "

    "The next-year model is an educational prototype and has not been externally validated or calibrated for real-world company decisions. "

    "Use the output as a prompt for further review by a qualified CA/financial professional."

)



# ==========================================

# AI FINANCIAL DOCUMENT ASSISTANT

# ==========================================



st.divider()

st.header("🤖 AI Financial Assistant")

st.write("Upload a report using the single sidebar uploader. Use the Extract Financial Data with AI button directly below it, then ask questions about the extracted figures here.")



ai_document_context = json.dumps(

    {

        "financial_records": records,

        "bankruptcy_risk_analysis": risk_rows,

        "latest_analysis": latest,

    },

    ensure_ascii=False,

    default=str,

    indent=2,

)



ai_document_text = ""
if uploaded is not None:
    if st.session_state.get("ai_extracted_filename") != uploaded.name:
        st.session_state.pop("ai_extracted_records", None)
        st.session_state.pop("ai_extracted_filename", None)
    try:
        ai_document_text = extract_document_text(
            uploaded.name,
            uploaded.getvalue(),
        )
        st.success(f"Document successfully read: {uploaded.name}")

        st.text_area(

            "Extracted document preview",

            ai_document_text[:3000],

            height=200,

        )





    except Exception as e:

        st.error(f"Document reading error: {e}")



if ai_document_text:

    ai_document_context += "\n\nUPLOADED DOCUMENT CONTENT:\n" + ai_document_text

ai_document_context = ai_document_context[:25000]



if "ai_chat_history" not in st.session_state:

    st.session_state.ai_chat_history = []



for message in st.session_state.ai_chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])



user_question = st.chat_input("Ask AI about your financial data...")

if user_question:

    st.session_state.ai_chat_history.append({"role": "user", "content": user_question})

    with st.chat_message("user"):

        st.markdown(user_question)

    with st.chat_message("assistant"):

        with st.spinner("AI is analysing your financial data..."):

            ai_response = answer_question(user_question, ai_document_context)

            st.markdown(ai_response)

    st.session_state.ai_chat_history.append({"role": "assistant", "content": ai_response})



if st.button("Clear AI Chat"):

    st.session_state.ai_chat_history = []

    st.rerun()
