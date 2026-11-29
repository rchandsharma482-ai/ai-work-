

from pathlib import Path
import duckdb

# Dataset location
file_path = (
    Path(__file__).resolve().parent
    / "sample_data"
    / "company_years.parquet"
)

# Check dataset
if not file_path.exists():
    print("ERROR: Dataset file not found:", file_path)
    raise SystemExit

print("Dataset found:", file_path)
print("Connecting to dataset...")

connection = duckdb.connect()

parquet_path = str(file_path).replace("\\", "/")

# Inspect dataset columns
query = f"DESCRIBE SELECT * FROM read_parquet('{parquet_path}')"
columns = connection.execute(query).fetchall()

print("\n===== DATASET COLUMNS =====")

for column in columns:
    print(column[0], "->", column[1])

# Display first five records
print("\n===== FIRST FIVE RECORDS =====")

rows = connection.execute(
    f"SELECT * FROM read_parquet('{parquet_path}') LIMIT 5"
).fetchall()

for row in rows:
    print(row)

connection.close()

print("\nDataset inspection completed!")
