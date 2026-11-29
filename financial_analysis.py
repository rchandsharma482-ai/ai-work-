def safe_divide(numerator, denominator):
    """Return a finite ratio, or None when inputs cannot produce one."""
    try:
        numerator = float(numerator)
        denominator = float(denominator)
        if denominator == 0 or not __import__("math").isfinite(numerator) or not __import__("math").isfinite(denominator):
            return None
        result = numerator / denominator
        return result if __import__("math").isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def add_financial_metrics(records):
    """Calculate ratios in ascending financial-year order."""
    output = []
    previous_revenue = None
    for source in sorted(records, key=lambda item: int(item["Year"])):
        row = dict(source)
        row["Working_Capital"] = row["Current_Assets"] - row["Current_Liabilities"]
        row["Current_Ratio"] = safe_divide(row["Current_Assets"], row["Current_Liabilities"])
        row["Debt_to_Assets"] = safe_divide(row["Total_Liabilities"], row["Total_Assets"])
        row["Net_Profit_Margin"] = safe_divide(row["Net_Income"], row["Revenue"])
        row["ROA"] = safe_divide(row["Net_Income"], row["Total_Assets"])
        row["Interest_Coverage"] = safe_divide(row["EBIT"], row["Interest_Expense"])
        row["OCF_to_Liabilities"] = safe_divide(row["Operating_Cash_Flow"], row["Total_Liabilities"])
        if previous_revenue is None or previous_revenue == 0:
            row["Revenue_Growth"] = None
        else:
            row["Revenue_Growth"] = (row["Revenue"] - previous_revenue) / abs(previous_revenue)
        previous_revenue = row["Revenue"]
        output.append(row)
    return output


def get_latest_interpretations(row):
    return [
        ("Current ratio", row["Current_Ratio"], "Below 1 can indicate short-term liquidity pressure; interpret with industry context."),
        ("Debt-to-assets", row["Debt_to_Assets"], "Higher values indicate more liabilities relative to assets."),
        ("Net profit margin", row["Net_Profit_Margin"], "Negative or falling margin may indicate profitability pressure."),
        ("Return on assets (ROA)", row["ROA"], "Negative ROA means the company reported a loss relative to its asset base."),
        ("Interest coverage", row["Interest_Coverage"], "Below 1 means EBIT is less than interest expense."),
        ("Operating cash flow / liabilities", row["OCF_to_Liabilities"], "Negative operating cash flow may weaken debt-servicing capacity."),
    ]
