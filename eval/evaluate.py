#!/usr/bin/env python3
"""
AI Finance Coach - Phase 3 Quantitative Evaluation & Baseline Comparison Suite
Benchmarks:
1. NLP Transaction Classifier vs. Majority-Class & Raw-Substring Baselines (60 labeled transactions)
2. NLU Intent & Entity Extraction (30 labeled natural language queries)
3. Deterministic Financial Engine vs. Naive Balance-Check Baseline (30 simulated scenarios)
"""

import json
import os
import sys
import tempfile

# Ensure repo root is on sys.path when invoked directly as python3 eval/evaluate.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple

from src.classifier import CATEGORIES, KEYWORD_DICTIONARY, classify_transaction
from src.database import init_db, get_connection
from src.financial_engine import evaluate_purchase
from src.ai_coach import extract_entities, recognize_intent


# ---------------------------------------------------------------------------
# 1. Labeled Transaction Classification Benchmark (60 samples, 9 categories)
# ---------------------------------------------------------------------------
LABELED_TRANSACTIONS: List[Tuple[str, str]] = [
    # Groceries (8)
    ("TRADER JOES #112 LONG BEACH", "Groceries"),
    ("RALPHS GROCERY #0412", "Groceries"),
    ("VONS MARKET #2241", "Groceries"),
    ("WHOLE FOODS MKT #102", "Groceries"),
    ("SPROUTS FARMERS MARKET", "Groceries"),
    ("ALDI #0894 LAKEWOOD", "Groceries"),
    ("COSTCO WHOLESALE #0424", "Groceries"),
    ("7-ELEVEN SNACKS & DRINKS", "Groceries"),
    # Dining Out (8)
    ("STARBUCKS STORE 08492", "Dining Out"),
    ("CHIPOTLE ONLINE ORDER", "Dining Out"),
    ("IN-N-OUT BURGER LONG BEACH", "Dining Out"),
    ("PANDA EXPRESS CSULB", "Dining Out"),
    ("BOBA TIME LONG BEACH", "Dining Out"),
    ("DOORDASH*THAI NOODLE", "Dining Out"),
    ("UBEREATS*SUSHI PALACE", "Dining Out"),
    ("LOCAL COFFEE & BAKERY", "Dining Out"),
    # Books & Supplies (6)
    ("CSULB 49ER BOOKSTORE", "Books & Supplies"),
    ("CHEGG STUDY TEXTBOOK RENTAL", "Books & Supplies"),
    ("PEARSON EDUCATION COURSE", "Books & Supplies"),
    ("CENGAGE LEARNING MATERIALS", "Books & Supplies"),
    ("BARNES & NOBLE CAMPUS STORE", "Books & Supplies"),
    ("LAB MANUAL & STATIONERY", "Books & Supplies"),
    # Transportation (7)
    ("CHEVRON 0341 GAS STATION", "Transportation"),
    ("SHELL OIL #57442", "Transportation"),
    ("ARCO AMPM FUEL #821", "Transportation"),
    ("UBER TRIP HELP.UBER.COM", "Transportation"),
    ("LYFT *RIDE TUE 4PM", "Transportation"),
    ("CSULB CAMPUS PARKING PERMIT", "Transportation"),
    ("LA METRO TRANSIT PASS", "Transportation"),
    # Rent & Housing (5)
    ("APARTMENT LEASING RENT", "Rent & Housing"),
    ("BEACHVIEW PROPERTY MANAGEMENT", "Rent & Housing"),
    ("CSULB RESIDENCE HALL HOUSING", "Rent & Housing"),
    ("MONTHLY APARTMENT RENT", "Rent & Housing"),
    ("VENMO PAYMENT ROOMMATE", "Rent & Housing"),
    # Utilities (7)
    ("SCE EDISON ELECTRIC BILL", "Utilities"),
    ("SPECTRUM INTERNET WIFI", "Utilities"),
    ("MINT MOBILE STUDENT PLAN", "Utilities"),
    ("VERIZON WIRELESS AUTOPAY", "Utilities"),
    ("T-MOBILE MONTHLY UTILITY", "Utilities"),
    ("CITY WATER & WASTE SERVICE", "Utilities"),
    ("APPLE.COM/BILL ICLOUD", "Utilities"),
    # Entertainment (7)
    ("SPOTIFY USA PREMIUM", "Entertainment"),
    ("NETFLIX.COM MONTHLY SUB", "Entertainment"),
    ("AMC THEATRES MOVIE TICKET", "Entertainment"),
    ("STEAM GAMES PURCHASE", "Entertainment"),
    ("TICKETMASTER CONCERT PASS", "Entertainment"),
    ("NINTENDO ESHOP DIGITAL", "Entertainment"),
    ("REGAL CINEMA IMAX", "Entertainment"),
    # Shopping (7)
    ("TARGET CAMPUS COMMONS", "Shopping"),
    ("WALMART SUPERCENTER #301", "Shopping"),
    ("BEST BUY ELECTRONICS #119", "Shopping"),
    ("NIKE.COM APPAREL ORDER", "Shopping"),
    ("LAS VEGAS GIFT SHOP", "Shopping"),
    ("APPLE.COM ONLINE STORE", "Shopping"),
    ("AMAZON.COM*DESK LAMP", "Shopping"),
    # Personal Care (5)
    ("CVS/PHARMACY #09412", "Personal Care"),
    ("WALGREENS #05112", "Personal Care"),
    ("MAIN ST BARBER SHOP", "Personal Care"),
    ("24 HOUR FITNESS GYM", "Personal Care"),
    ("SEPHORA SKINCARE #114", "Personal Care"),
]


# ---------------------------------------------------------------------------
# 2. Labeled NLU Queries (30 samples across 5 intents)
# ---------------------------------------------------------------------------
LABELED_QUERIES: List[Dict[str, Any]] = [
    {"query": "Can I afford to spend $25 on dinner at Chipotle tonight?", "intent": "AFFORDABILITY_CHECK", "amount": 25.0, "category": "Dining Out"},
    {"query": "Should I buy a $45 textbook from the bookstore?", "intent": "AFFORDABILITY_CHECK", "amount": 45.0, "category": "Books & Supplies"},
    {"query": "Can I spend $70 on concert tickets this weekend?", "intent": "AFFORDABILITY_CHECK", "amount": 70.0, "category": "Entertainment"},
    {"query": "Can I buy an $850 new laptop for class?", "intent": "AFFORDABILITY_CHECK", "amount": 850.0, "category": "Shopping"},
    {"query": "Can I afford a $2000 used car right now?", "intent": "AFFORDABILITY_CHECK", "amount": 2000.0, "category": "Shopping"},
    {"query": "Is 35 dollars for groceries at Trader Joe's okay?", "intent": "AFFORDABILITY_CHECK", "amount": 35.0, "category": "Groceries"},
    {"query": "Should I pay 18 bucks for an Uber home?", "intent": "AFFORDABILITY_CHECK", "amount": 18.0, "category": "Transportation"},
    {"query": "Can I spend 12.50 on coffee and a pastry?", "intent": "AFFORDABILITY_CHECK", "amount": 12.50, "category": "Dining Out"},
    {"query": "Can I afford a $30 haircut at the barber?", "intent": "AFFORDABILITY_CHECK", "amount": 30.0, "category": "Personal Care"},
    {"query": "Should I buy $60 shoes from Nike?", "intent": "AFFORDABILITY_CHECK", "amount": 60.0, "category": "Shopping"},
    {"query": "Can I spend $15 on Steam games tonight?", "intent": "AFFORDABILITY_CHECK", "amount": 15.0, "category": "Entertainment"},
    {"query": "Can I afford $40 for gas at Chevron?", "intent": "AFFORDABILITY_CHECK", "amount": 40.0, "category": "Transportation"},
    {"query": "Can I buy a $55 hoodie at Target?", "intent": "AFFORDABILITY_CHECK", "amount": 55.0, "category": "Shopping"},
    {"query": "Can I afford 2 movie tickets at $18 each?", "intent": "AFFORDABILITY_CHECK", "amount": 36.0, "category": "Entertainment"},
    {"query": "Can I buy a $95 grocery haul at Ralphs?", "intent": "AFFORDABILITY_CHECK", "amount": 95.0, "category": "Groceries"},
    {"query": "What bills are due in the next two weeks?", "intent": "BILL_QUERY", "amount": None, "category": None},
    {"query": "When is my rent payment due?", "intent": "BILL_QUERY", "amount": None, "category": None},
    {"query": "List my upcoming recurring subscriptions.", "intent": "BILL_QUERY", "amount": None, "category": None},
    {"query": "Do I have any bills coming up soon?", "intent": "BILL_QUERY", "amount": None, "category": None},
    {"query": "How much safe-to-spend money do I have left?", "intent": "BUDGET_QUERY", "amount": None, "category": None},
    {"query": "What is my current checking balance?", "intent": "BUDGET_QUERY", "amount": None, "category": None},
    {"query": "How much budget is remaining for dining out?", "intent": "BUDGET_QUERY", "amount": None, "category": None},
    {"query": "Check my remaining spending money for the month.", "intent": "BUDGET_QUERY", "amount": None, "category": None},
    {"query": "How can I save more money this semester?", "intent": "SAVINGS_ADVICE", "amount": None, "category": None},
    {"query": "Give me a tip for building an emergency fund.", "intent": "SAVINGS_ADVICE", "amount": None, "category": None},
    {"query": "Any advice on paying down student debt faster?", "intent": "SAVINGS_ADVICE", "amount": None, "category": None},
    {"query": "What savings advice do you have for me?", "intent": "SAVINGS_ADVICE", "amount": None, "category": None},
    {"query": "Hello coach!", "intent": "GENERAL", "amount": None, "category": None},
    {"query": "What can you help me with?", "intent": "GENERAL", "amount": None, "category": None},
    {"query": "Thanks for the help!", "intent": "GENERAL", "amount": None, "category": None},
]


# ---------------------------------------------------------------------------
# 3. Simulated Financial Scenarios (30 scenarios across risk levels)
# ---------------------------------------------------------------------------
FINANCIAL_SCENARIOS: List[Dict[str, Any]] = [
    # (checking, upcoming_bills_14d, buffer, cat_budget, cat_spent, purchase_amt, expected_decision, expected_status)
    {"id": "FS-01", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 180.0, "cat_spent": 44.85, "amount": 25.0, "expected": "SAFE"},
    {"id": "FS-02", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 240.0, "cat_spent": 87.65, "amount": 60.0, "expected": "SAFE"},
    {"id": "FS-03", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 150.0, "cat_spent": 123.45, "amount": 20.0, "expected": "SAFE"},
    {"id": "FS-04", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 150.0, "cat_spent": 123.45, "amount": 40.0, "expected": "CAUTION"},
    {"id": "FS-05", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 75.0, "cat_spent": 16.50, "amount": 70.0, "expected": "CAUTION"},
    {"id": "FS-06", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 600.0, "cat_spent": 0.0, "amount": 550.0, "expected": "CAUTION"},
    {"id": "FS-07", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 100.0, "cat_spent": 27.60, "amount": 850.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-08", "checking": 1450.0, "bills": 720.99, "buffer": 250.0, "cat_limit": 100.0, "cat_spent": 27.60, "amount": 2000.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-09", "checking": 900.0, "bills": 650.0, "buffer": 200.0, "cat_limit": 150.0, "cat_spent": 20.0, "amount": 40.0, "expected": "SAFE"},
    {"id": "FS-10", "checking": 900.0, "bills": 650.0, "buffer": 200.0, "cat_limit": 150.0, "cat_spent": 20.0, "amount": 100.0, "expected": "CAUTION"},
    {"id": "FS-11", "checking": 900.0, "bills": 650.0, "buffer": 200.0, "cat_limit": 400.0, "cat_spent": 0.0, "amount": 300.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-12", "checking": 500.0, "bills": 400.0, "buffer": 150.0, "cat_limit": 100.0, "cat_spent": 0.0, "amount": 50.0, "expected": "CAUTION"},
    {"id": "FS-13", "checking": 500.0, "bills": 400.0, "buffer": 150.0, "cat_limit": 200.0, "cat_spent": 0.0, "amount": 150.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-14", "checking": 500.0, "bills": 0.0, "buffer": 100.0, "cat_limit": 100.0, "cat_spent": 80.0, "amount": 15.0, "expected": "SAFE"},
    {"id": "FS-15", "checking": 500.0, "bills": 0.0, "buffer": 100.0, "cat_limit": 100.0, "cat_spent": 80.0, "amount": 35.0, "expected": "CAUTION"},
    {"id": "FS-16", "checking": 2200.0, "bills": 950.0, "buffer": 300.0, "cat_limit": 200.0, "cat_spent": 50.0, "amount": 120.0, "expected": "SAFE"},
    {"id": "FS-17", "checking": 2200.0, "bills": 950.0, "buffer": 300.0, "cat_limit": 200.0, "cat_spent": 50.0, "amount": 180.0, "expected": "CAUTION"},
    {"id": "FS-18", "checking": 2200.0, "bills": 950.0, "buffer": 300.0, "cat_limit": 1200.0, "cat_spent": 0.0, "amount": 1100.0, "expected": "CAUTION"},
    {"id": "FS-19", "checking": 2200.0, "bills": 950.0, "buffer": 300.0, "cat_limit": 1500.0, "cat_spent": 0.0, "amount": 1400.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-20", "checking": 300.0, "bills": 280.0, "buffer": 100.0, "cat_limit": 100.0, "cat_spent": 0.0, "amount": 35.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-21", "checking": 300.0, "bills": 280.0, "buffer": 100.0, "cat_limit": 100.0, "cat_spent": 0.0, "amount": 15.0, "expected": "CAUTION"},
    {"id": "FS-22", "checking": 1800.0, "bills": 800.0, "buffer": 250.0, "cat_limit": 250.0, "cat_spent": 100.0, "amount": 140.0, "expected": "SAFE"},
    {"id": "FS-23", "checking": 1800.0, "bills": 800.0, "buffer": 250.0, "cat_limit": 250.0, "cat_spent": 210.0, "amount": 60.0, "expected": "CAUTION"},
    {"id": "FS-24", "checking": 1800.0, "bills": 800.0, "buffer": 250.0, "cat_limit": 1200.0, "cat_spent": 0.0, "amount": 1050.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-25", "checking": 1200.0, "bills": 700.0, "buffer": 200.0, "cat_limit": 150.0, "cat_spent": 30.0, "amount": 100.0, "expected": "SAFE"},
    {"id": "FS-26", "checking": 1200.0, "bills": 700.0, "buffer": 200.0, "cat_limit": 150.0, "cat_spent": 30.0, "amount": 350.0, "expected": "CAUTION"},
    {"id": "FS-27", "checking": 1200.0, "bills": 700.0, "buffer": 200.0, "cat_limit": 600.0, "cat_spent": 0.0, "amount": 550.0, "expected": "NOT RECOMMENDED"},
    {"id": "FS-28", "checking": 750.0, "bills": 300.0, "buffer": 250.0, "cat_limit": 120.0, "cat_spent": 40.0, "amount": 75.0, "expected": "SAFE"},
    {"id": "FS-29", "checking": 750.0, "bills": 300.0, "buffer": 250.0, "cat_limit": 120.0, "cat_spent": 40.0, "amount": 250.0, "expected": "CAUTION"},
    {"id": "FS-30", "checking": 750.0, "bills": 300.0, "buffer": 250.0, "cat_limit": 800.0, "cat_spent": 0.0, "amount": 800.0, "expected": "NOT RECOMMENDED"},
]


def _raw_substring_baseline(raw_description: str) -> str:
    """Uncleaned baseline that checks raw substring matches without word boundaries."""
    lowered = raw_description.lower()
    scores = {cat: 0.0 for cat in CATEGORIES}
    for cat, kws in KEYWORD_DICTIONARY.items():
        for kw, weight in kws.items():
            if kw in lowered:
                scores[cat] += weight
    best = max(scores, key=lambda c: scores[c])
    return best if scores[best] > 0 else "Shopping"


def _compute_classification_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    """Computes overall accuracy and macro-averaged precision, recall, F1."""
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if y_true else 0.0

    per_class = {}
    precisions, recalls, f1s = [], [], []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support
        }
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    return {
        "total": len(y_true),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        "macro_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class
    }


def evaluate_classifier_suite() -> Dict[str, Any]:
    """Evaluates the NLP transaction classifier against two baselines."""
    y_true = [label for _, label in LABELED_TRANSACTIONS]
    majority_label = Counter(y_true).most_common(1)[0][0]

    preds_majority = [majority_label for _ in LABELED_TRANSACTIONS]
    preds_raw_substr = [_raw_substring_baseline(desc) for desc, _ in LABELED_TRANSACTIONS]

    preds_model = []
    failures = []
    for desc, expected in LABELED_TRANSACTIONS:
        pred_cat, conf, expl = classify_transaction(desc)
        preds_model.append(pred_cat)
        if pred_cat != expected:
            failures.append({
                "description": desc,
                "expected": expected,
                "predicted": pred_cat,
                "confidence": conf,
                "explanation": expl
            })

    return {
        "dataset_size": len(LABELED_TRANSACTIONS),
        "majority_baseline": _compute_classification_metrics(y_true, preds_majority, CATEGORIES),
        "raw_substring_baseline": _compute_classification_metrics(y_true, preds_raw_substr, CATEGORIES),
        "proposed_classifier": _compute_classification_metrics(y_true, preds_model, CATEGORIES),
        "failures": failures
    }


def evaluate_nlu_suite() -> Dict[str, Any]:
    """Evaluates intent recognition and dollar/category extraction."""
    intent_correct = 0
    amount_total = 0
    amount_correct = 0
    cat_total = 0
    cat_correct = 0
    failures = []

    for item in LABELED_QUERIES:
        query = item["query"]
        exp_intent = item["intent"]
        exp_amount = item["amount"]
        exp_cat = item["category"]

        pred_amount, pred_cat = extract_entities(query)
        pred_intent = recognize_intent(query, pred_amount)

        if pred_intent == exp_intent:
            intent_correct += 1
        else:
            failures.append({"query": query, "type": "INTENT", "expected": exp_intent, "predicted": pred_intent})

        if exp_amount is not None:
            amount_total += 1
            if pred_amount is not None and abs(pred_amount - exp_amount) < 0.01:
                amount_correct += 1
            else:
                failures.append({"query": query, "type": "AMOUNT", "expected": exp_amount, "predicted": pred_amount})

        if exp_cat is not None:
            cat_total += 1
            if pred_cat == exp_cat:
                cat_correct += 1
            else:
                failures.append({"query": query, "type": "CATEGORY", "expected": exp_cat, "predicted": pred_cat})

    total = len(LABELED_QUERIES)
    return {
        "total_queries": total,
        "intent_accuracy": round(intent_correct / total, 4),
        "amount_extraction_accuracy": round(amount_correct / amount_total, 4) if amount_total else 0.0,
        "category_extraction_accuracy": round(cat_correct / cat_total, 4) if cat_total else 0.0,
        "failures": failures
    }


def evaluate_financial_engine_suite() -> Dict[str, Any]:
    """Evaluates deterministic affordability decisions vs. a naive checking-balance baseline."""
    fd, temp_db = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        init_db(temp_db)
        base_date = datetime.now().date()
        due_within_14d = (base_date + timedelta(days=5)).day

        engine_correct = 0
        naive_correct = 0
        risky_scenarios = 0
        naive_false_approvals = 0
        coach_caught_risks = 0
        failures = []

        for sc in FINANCIAL_SCENARIOS:
            conn = get_connection(temp_db)
            cur = conn.cursor()
            cur.execute("DELETE FROM accounts")
            cur.execute("DELETE FROM recurring_bills")
            cur.execute("DELETE FROM budget_categories")
            cur.execute(
                "INSERT INTO accounts (user_name, checking_balance, savings_balance, monthly_income, emergency_buffer) VALUES (?, ?, ?, ?, ?)",
                ("Eval Student", sc["checking"], 500.0, 1800.0, sc["buffer"])
            )
            if sc["bills"] > 0:
                cur.execute(
                    "INSERT INTO recurring_bills (title, amount, due_day_of_month, category, is_autopay) VALUES (?, ?, ?, ?, ?)",
                    ("Scheduled Bills Bundle", sc["bills"], due_within_14d, "Rent & Housing", 1)
                )
            cur.execute(
                "INSERT INTO budget_categories (category, monthly_budget, current_spent) VALUES (?, ?, ?)",
                ("Shopping", sc["cat_limit"], sc["cat_spent"])
            )
            conn.commit()
            conn.close()

            res = evaluate_purchase(sc["amount"], "Shopping", temp_db)
            pred = res["decision"]
            expected = sc["expected"]

            if pred == expected:
                engine_correct += 1
            else:
                failures.append({"scenario": sc["id"], "expected": expected, "predicted": pred, "status": res["status_code"]})

            # Naive baseline: only checks if purchase <= checking balance
            naive_pred = "SAFE" if sc["amount"] <= sc["checking"] else "NOT RECOMMENDED"
            if naive_pred == expected:
                naive_correct += 1

            if expected in ("CAUTION", "NOT RECOMMENDED"):
                risky_scenarios += 1
                if naive_pred == "SAFE":
                    naive_false_approvals += 1
                if pred in ("CAUTION", "NOT RECOMMENDED"):
                    coach_caught_risks += 1

        total = len(FINANCIAL_SCENARIOS)
        return {
            "total_scenarios": total,
            "engine_accuracy": round(engine_correct / total, 4),
            "naive_baseline_accuracy": round(naive_correct / total, 4),
            "risky_scenarios_count": risky_scenarios,
            "naive_false_approvals": naive_false_approvals,
            "coach_risk_prevention_rate": round(coach_caught_risks / risky_scenarios, 4) if risky_scenarios else 1.0,
            "failures": failures
        }
    finally:
        if os.path.exists(temp_db):
            os.remove(temp_db)


def run_full_evaluation(save_json: bool = False) -> Dict[str, Any]:
    """Runs all three evaluation suites and returns aggregated metrics."""
    clf_res = evaluate_classifier_suite()
    nlu_res = evaluate_nlu_suite()
    eng_res = evaluate_financial_engine_suite()

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "transaction_classifier": clf_res,
        "nlu_pipeline": nlu_res,
        "financial_engine": eng_res
    }

    if save_json:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def print_evaluation_report(report: Dict[str, Any]) -> None:
    """Formats and prints evaluation metrics and failure analysis to stdout."""
    clf = report["transaction_classifier"]
    nlu = report["nlu_pipeline"]
    eng = report["financial_engine"]

    print("\n=====================================================================")
    print("   CECS 451 PHASE 3 QUANTITATIVE EVALUATION & BASELINE COMPARISON")
    print("=====================================================================\n")

    print("1. NLP TRANSACTION CLASSIFIER (N = {0} labeled transactions, 9 categories)".format(clf["dataset_size"]))
    print("   ------------------------------------------------------------------")
    print(f"   {'Model / Baseline':<32} {'Accuracy':>10} {'Macro-P':>10} {'Macro-R':>10} {'Macro-F1':>10}")
    for key, label in [
        ("majority_baseline", "Majority-Class Baseline"),
        ("raw_substring_baseline", "Raw Substring Baseline"),
        ("proposed_classifier", "AI Finance Coach Classifier")
    ]:
        m = clf[key]
        print(f"   {label:<32} {m['accuracy']*100:>9.1f}% {m['macro_precision']*100:>9.1f}% {m['macro_recall']*100:>9.1f}% {m['macro_f1']*100:>9.1f}%")

    if clf["failures"]:
        print("\n   Classifier Failure Analysis:")
        for f in clf["failures"]:
            print(f"   - '{f['description']}': Expected [{f['expected']}], Got [{f['predicted']}] (conf={f['confidence']})")
    else:
        print("\n   Classifier Failure Analysis: 0 misclassifications on benchmark set.")

    print("\n2. NLU INTENT & ENTITY EXTRACTION (N = {0} student queries)".format(nlu["total_queries"]))
    print("   ------------------------------------------------------------------")
    print(f"   Intent Classification Accuracy:  {nlu['intent_accuracy']*100:.1f}%")
    print(f"   Amount Extraction Accuracy:      {nlu['amount_extraction_accuracy']*100:.1f}%")
    print(f"   Category Extraction Accuracy:    {nlu['category_extraction_accuracy']*100:.1f}%")
    if nlu["failures"]:
        print("\n   NLU Failure Analysis:")
        for f in nlu["failures"]:
            print(f"   - [{f['type']}] '{f['query']}': Expected {f['expected']}, Got {f['predicted']}")

    print("\n3. DETERMINISTIC FINANCIAL ENGINE vs. NAIVE BALANCE BASELINE (N = {0})".format(eng["total_scenarios"]))
    print("   ------------------------------------------------------------------")
    print(f"   Naive Balance-Only Baseline Accuracy:   {eng['naive_baseline_accuracy']*100:.1f}%")
    print(f"   AI Finance Coach Engine Accuracy:       {eng['engine_accuracy']*100:.1f}%")
    print(f"   Risky Scenarios (Caution/Reject):       {eng['risky_scenarios_count']}")
    print(f"   Naive Baseline False Approvals:         {eng['naive_false_approvals']} / {eng['risky_scenarios_count']}")
    print(f"   Coach Risk Prevention Rate:             {eng['coach_risk_prevention_rate']*100:.1f}%")
    if eng["failures"]:
        print("\n   Financial Engine Discrepancies:")
        for f in eng["failures"]:
            print(f"   - {f['scenario']}: Expected {f['expected']}, Got {f['predicted']} ({f['status']})")
    print("\n=====================================================================\n")


if __name__ == "__main__":
    res = run_full_evaluation(save_json=True)
    print_evaluation_report(res)
