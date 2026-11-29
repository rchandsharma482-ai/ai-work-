def calculate_altman_z_score(data):

    required = [
        "Current_Assets",
        "Current_Liabilities",
        "Total_Assets",
        "Retained_Earnings",
        "EBIT",
        "Total_Equity",
        "Total_Liabilities",
        "Revenue"
    ]

    for key in required:
        if key not in data or data[key] is None:
            raise ValueError(f"Missing financial data: {key}")

    total_assets = float(data["Total_Assets"])
    total_liabilities = float(data["Total_Liabilities"])

    if total_assets <= 0 or total_liabilities <= 0:
        raise ValueError("Total assets and liabilities must be positive.")

    working_capital = (
        float(data["Current_Assets"])
        - float(data["Current_Liabilities"])
    )

    x1 = working_capital / total_assets
    x2 = float(data["Retained_Earnings"]) / total_assets
    x3 = float(data["EBIT"]) / total_assets
    x4 = float(data.get("Book_Equity", data.get("Total_Equity"))) / total_liabilities
    x5 = float(data["Revenue"]) / total_assets

    z_score = (
        0.717 * x1
        + 0.847 * x2
        + 3.107 * x3
        + 0.420 * x4
        + 0.998 * x5
    )

    if z_score > 2.90:
        category = "Safe Zone"

    elif z_score >= 1.23:
        category = "Grey Zone"

    else:
        category = "Distress Zone"

    return {
        "Z_Score": round(z_score, 3),
        "Category": category,
        "X1": round(x1, 3),
        "X2": round(x2, 3),
        "X3": round(x3, 3),
        "X4": round(x4, 3),
        "X5": round(x5, 3)
    }