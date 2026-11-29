def assess_one_year(row):
    points = 0
    warnings = []

    current_ratio = row["Current_Ratio"]
    debt_assets = row["Debt_to_Assets"]
    interest_cover = row["Interest_Coverage"]
    revenue_growth = row["Revenue_Growth"]

    if current_ratio is not None:
        if current_ratio < 1:
            points += 20
            warnings.append("Current ratio is below 1: possible short-term liquidity pressure.")
        elif current_ratio < 1.2:
            points += 10
            warnings.append("Current ratio is below 1.2: monitor short-term liquidity.")

    if debt_assets is not None:
        if debt_assets > 0.80:
            points += 20
            warnings.append("Liabilities exceed 80% of assets: high leverage indicator.")
        elif debt_assets > 0.60:
            points += 10
            warnings.append("Liabilities exceed 60% of assets: elevated leverage indicator.")

    if row["Net_Income"] < 0:
        points += 15
        warnings.append("Company reported a net loss.")

    if row["EBIT"] < 0:
        points += 15
        warnings.append("EBIT is negative: operating earnings are under pressure.")

    if row["Operating_Cash_Flow"] < 0:
        points += 15
        warnings.append("Operating cash flow is negative.")

    if interest_cover is not None and interest_cover < 1:
        points += 15
        warnings.append("Interest coverage is below 1: EBIT does not cover interest expense.")

    if revenue_growth is not None and revenue_growth < -0.15:
        points += 10
        warnings.append("Revenue declined by more than 15% year over year.")

    return min(points, 100), warnings


def assess_all_years(rows):
    results = []
    for row in rows:
        score, warnings = assess_one_year(row)
        result = dict(row)
        result["risk_points"] = score
        result["warnings"] = warnings
        results.append(result)
    return results


def risk_band(points):
    if points < 20:
        return "Low"
    if points < 40:
        return "Moderate"
    return "High"
