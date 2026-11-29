def build_recommendations(row):
    actions = []

    if row["Current_Ratio"] is not None and row["Current_Ratio"] < 1.2:
        actions.append("Prepare a short-term cash forecast and review overdue receivables and upcoming payments.")

    if row["Debt_to_Assets"] is not None and row["Debt_to_Assets"] > 0.60:
        actions.append("Review loan maturity dates, interest costs, repayment schedules and any lender covenants.")

    if row["Net_Income"] < 0 or row["EBIT"] < 0:
        actions.append("Review product/service profitability and identify the largest controllable operating costs.")

    if row["Operating_Cash_Flow"] < 0:
        actions.append("Reconcile operating cash flow to reported profit and investigate working-capital movements.")

    if row["Interest_Coverage"] is not None and row["Interest_Coverage"] < 1:
        actions.append("Escalate the interest-servicing concern for professional review and assess funding options.")

    if row["Revenue_Growth"] is not None and row["Revenue_Growth"] < -0.15:
        actions.append("Investigate the revenue decline by customer, product and market segment.")

    if not actions:
        actions.append("Continue quarterly monitoring and compare actual results with budgets and suitable industry benchmarks.")

    return actions
