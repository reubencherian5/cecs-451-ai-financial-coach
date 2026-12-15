"""
AI Finance Coach - Deterministic Financial Rules & Forecasting Engine
Implements verifiable mathematical models for cash-flow forecasting,
discretionary safe-to-spend limits, and purchase affordability evaluation.
"""

import calendar
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from src.database import get_connection, DB_PATH


def get_financial_snapshot(db_path: str = DB_PATH) -> Dict[str, Any]:
    """
    Computes an integrated financial state snapshot:
    - Liquid checking balance
    - Savings balance
    - Emergency buffer
    - Upcoming bills in the next 14-day window
    - True discretionary Safe-to-Spend balance
    - Category budget utilization
    """
    conn = get_connection(db_path)
    cursor = conn.cursor()

    # 1. Account balances
    cursor.execute("SELECT checking_balance, savings_balance, monthly_income, emergency_buffer FROM accounts LIMIT 1")
    acc = cursor.fetchone()
    if not acc:
        checking = 1450.0
        savings = 800.0
        income = 1800.0
        buffer_amt = 250.0
    else:
        checking = float(acc["checking_balance"])
        savings = float(acc["savings_balance"])
        income = float(acc["monthly_income"])
        buffer_amt = float(acc["emergency_buffer"])

    # 2. Upcoming bills in 14-day window
    today = datetime.now()
    current_day = today.day
    days_in_month = calendar.monthrange(today.year, today.month)[1]

    cursor.execute("SELECT title, amount, due_day_of_month, category, is_autopay FROM recurring_bills")
    all_bills = [dict(r) for r in cursor.fetchall()]

    upcoming_bills = []
    upcoming_bills_total = 0.0

    for bill in all_bills:
        due_day = bill["due_day_of_month"]
        effective_due_day = min(due_day, days_in_month)
        # Determine exact days until bill is due using actual calendar month length
        if effective_due_day >= current_day:
            days_away = effective_due_day - current_day
        else:
            days_away = (days_in_month - current_day) + due_day

        if 0 <= days_away <= 14:
            bill_entry = {
                **bill,
                "days_until_due": days_away,
                "formatted_due": f"in {days_away} days (Day {due_day})" if days_away > 0 else "Due today!"
            }
            upcoming_bills.append(bill_entry)
            upcoming_bills_total += float(bill["amount"])

    upcoming_bills.sort(key=lambda b: b["days_until_due"])

    # 3. Discretionary Safe-to-Spend
    # Safe-to-Spend = Checking Balance - Upcoming Bills (14d) - Emergency Safety Buffer
    safe_to_spend = max(0.0, checking - upcoming_bills_total - buffer_amt)

    # 4. Budget categories status
    cursor.execute("SELECT category, monthly_budget, current_spent FROM budget_categories")
    categories = []
    for r in cursor.fetchall():
        b_cat = r["category"]
        limit = float(r["monthly_budget"])
        spent = float(r["current_spent"])
        remaining = max(0.0, limit - spent)
        percent = min(100.0, (spent / limit) * 100.0) if limit > 0 else 0.0
        categories.append({
            "category": b_cat,
            "monthly_budget": limit,
            "current_spent": spent,
            "remaining": round(remaining, 2),
            "percent_used": round(percent, 1)
        })

    conn.close()

    return {
        "checking_balance": round(checking, 2),
        "savings_balance": round(savings, 2),
        "monthly_income": round(income, 2),
        "emergency_buffer": round(buffer_amt, 2),
        "upcoming_bills_14d": upcoming_bills,
        "upcoming_bills_total": round(upcoming_bills_total, 2),
        "safe_to_spend": round(safe_to_spend, 2),
        "categories": categories,
        "as_of_date": today.strftime("%Y-%m-%d")
    }


def evaluate_purchase(
    amount: float,
    category: Optional[str] = None,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """
    Deterministic rule-based affordability evaluation.
    Verifies purchase against liquid cash, upcoming bills, emergency buffer, and category budgets.
    """
    snapshot = get_financial_snapshot(db_path)
    checking = snapshot["checking_balance"]
    bills_total = snapshot["upcoming_bills_total"]
    buffer_amt = snapshot["emergency_buffer"]
    safe_to_spend = snapshot["safe_to_spend"]

    # Match category
    matched_category_info = None
    if category:
        for cat in snapshot["categories"]:
            if cat["category"].lower() == category.lower():
                matched_category_info = cat
                break

    # If no exact category matched, default to Shopping / Discretionary
    if not matched_category_info and snapshot["categories"]:
        for cat in snapshot["categories"]:
            if cat["category"].lower() in ["shopping", "entertainment"]:
                matched_category_info = cat
                break

    cat_name = matched_category_info["category"] if matched_category_info else "Discretionary"
    cat_limit = matched_category_info["monthly_budget"] if matched_category_info else 100.0
    cat_spent = matched_category_info["current_spent"] if matched_category_info else 0.0
    cat_remaining = matched_category_info["remaining"] if matched_category_info else 100.0

    cat_remaining_after = round(cat_remaining - amount, 2)
    safe_to_spend_after = round(safe_to_spend - amount, 2)
    projected_checking = round(checking - amount, 2)

    # Deterministic Decision Logic
    if amount > checking:
        decision = "NOT RECOMMENDED"
        status_code = "OVERDRAFT_RISK"
        rationale = (
            f"This purchase of ${amount:.2f} exceeds your total checking account balance of ${checking:.2f}. "
            "Proceeding would trigger immediate bank overdraft fees."
        )
        tradeoff = "Postpone this purchase until your next income deposit."

    elif amount > (checking - bills_total):
        decision = "NOT RECOMMENDED"
        status_code = "BILLS_AT_RISK"
        shortfall = round(amount - (checking - bills_total), 2)
        rationale = (
            f"You have ${bills_total:.2f} in fixed bills due within the next 14 days (including rent/utilities). "
            f"Spending ${amount:.2f} leaves you ${shortfall:.2f} short of meeting your scheduled obligations."
        )
        tradeoff = "Prioritize fixed bills first. Re-evaluate this purchase after scheduled payments clear."

    elif amount > safe_to_spend:
        decision = "CAUTION"
        status_code = "BUFFER_DEPLETION"
        dip_amount = round(amount - safe_to_spend, 2)
        rationale = (
            f"While you have enough to cover upcoming bills, this ${amount:.2f} purchase dips ${dip_amount:.2f} "
            f"into your ${buffer_amt:.2f} emergency safety buffer. Safe-to-spend is ${safe_to_spend:.2f}."
        )
        tradeoff = (
            f"If urgent, you can proceed, but reduce other discretionary spending by ${dip_amount:.2f} "
            "over the next week to restore your safety cushion."
        )

    elif cat_remaining_after < 0:
        decision = "CAUTION"
        status_code = "CATEGORY_OVER_BUDGET"
        over_budget = abs(cat_remaining_after)
        rationale = (
            f"Your cash flow allows this (${safe_to_spend:.2f} safe-to-spend), but it exceeds your monthly "
            f"{cat_name} budget by ${over_budget:.2f} (budget: ${cat_limit:.2f}, already spent: ${cat_spent:.2f})."
        )
        tradeoff = (
            f"To keep your monthly targets on track, reallocate ${over_budget:.2f} from another flexible category "
            "like Entertainment or Dining Out."
        )

    else:
        decision = "SAFE"
        status_code = "APPROVED"
        rationale = (
            f"The purchase of ${amount:.2f} is fully within your safe-to-spend allowance (${safe_to_spend:.2f}). "
            f"Your remaining safe-to-spend will be ${safe_to_spend_after:.2f}, with all upcoming bills and "
            f"your ${buffer_amt:.2f} emergency buffer completely protected."
        )
        tradeoff = f"You will still have ${cat_remaining_after:.2f} left in your {cat_name} budget."

    return {
        "decision": decision,
        "status_code": status_code,
        "amount": round(amount, 2),
        "category": cat_name,
        "checking_balance": checking,
        "upcoming_bills_total": bills_total,
        "emergency_buffer": buffer_amt,
        "safe_to_spend_before": safe_to_spend,
        "safe_to_spend_after": safe_to_spend_after,
        "projected_checking": projected_checking,
        "category_budget": cat_limit,
        "category_spent": cat_spent,
        "category_remaining_before": cat_remaining,
        "category_remaining_after": cat_remaining_after,
        "rationale": rationale,
        "tradeoff_suggestion": tradeoff
    }


if __name__ == "__main__":
    from pprint import pprint
    print("=== Financial Snapshot ===")
    pprint(get_financial_snapshot())
    print("\n=== Affordability Evaluation ($45 Dining Out) ===")
    pprint(evaluate_purchase(45.0, "Dining Out"))
    print("\n=== Affordability Evaluation ($800 Laptop) ===")
    pprint(evaluate_purchase(800.0, "Shopping"))
