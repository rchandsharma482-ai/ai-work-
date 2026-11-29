import sys

print("Python:", sys.version)

packages = [
    ("streamlit", "streamlit"),
    ("numpy", "numpy"),
    ("plotly", "plotly"),
    ("scikit-learn", "sklearn"),
    ("openpyxl", "openpyxl"),
]

failed = []
for display_name, module_name in packages:
    try:
        module = __import__(module_name)
        print(f"[OK] {display_name}: {getattr(module, '__version__', 'installed')}")
    except Exception as exc:
        failed.append(display_name)
        print(f"[ERROR] {display_name}: {exc}")

if failed:
    print("\\nSome packages are missing or failed to import:", ", ".join(failed))
    raise SystemExit(1)

print("\\nAll required packages imported successfully.")
