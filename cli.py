#!/usr/bin/env python3
"""
AI Finance Coach - CLI & Automated Verification Tool
Provides interactive terminal coaching, sample reproduction, and automated test runs.
"""

import sys
import os
import argparse

# Ensure local imports work regardless of working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.database import init_db
from src.seed_data import populate_seed_data
from src.classifier import classify_transaction
from src.financial_engine import get_financial_snapshot, evaluate_purchase
from src.ai_coach import process_user_query
from eval.evaluate import run_full_evaluation, print_evaluation_report


def print_banner():
    banner = """
===================================================================
       AI FINANCE COACH - PROTOTYPE (CECS 451 PHASE 2)
       Intelligent, Proactive Spending Guidance for Students
===================================================================
    """
    print(banner)


def show_summary():
    snapshot = get_financial_snapshot()
    print("\n--- CURRENT FINANCIAL SNAPSHOT ---")
    print(f"Liquid Checking Balance:  ${snapshot['checking_balance']:>8.2f}")
    print(f"Committed Savings:         ${snapshot['savings_balance']:>8.2f}")
    print(f"Monthly Net Income:        ${snapshot['monthly_income']:>8.2f}")
    print(f"Emergency Safety Buffer:   ${snapshot['emergency_buffer']:>8.2f}")
    print("-------------------------------------------------------------------")
    print(f"Upcoming Bills (14-Day):   ${snapshot['upcoming_bills_total']:>8.2f}")
    for b in snapshot["upcoming_bills_14d"]:
        print(f"   • {b['title']:<32} ${b['amount']:>6.2f} ({b['formatted_due']})")
    print("-------------------------------------------------------------------")
    print(f"DISCRETIONARY SAFE-TO-SPEND: ${snapshot['safe_to_spend']:>8.2f}")
    print("-------------------------------------------------------------------")
    print("Monthly Category Budgets:")
    for c in snapshot["categories"]:
        bar = "█" * int(c["percent_used"] / 10) + "░" * (10 - int(c["percent_used"] / 10))
        print(f"   • {c['category']:<18} [${c['current_spent']:>6.2f} / ${c['monthly_budget']:>6.2f}] {bar} {c['percent_used']:>5.1f}%")
    print("")


def run_interactive():
    print_banner()
    print("Type your spending question below, or type 'help', 'summary', or 'exit'.\n")
    show_summary()

    while True:
        try:
            user_input = input("\n[Student] > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Exiting AI Finance Coach. Have a great day!")
                break
            if user_input.lower() == "summary":
                show_summary()
                continue
            if user_input.lower() == "help":
                print("\nSample queries you can try:")
                print("  - Can I afford to spend $35 on sushi tonight?")
                print("  - Can I buy an $80 jacket right now?")
                print("  - Can I buy a new $900 laptop?")
                print("  - How much safe-to-spend money do I have left?")
                print("  - What bills do I have coming up?")
                continue

            result = process_user_query(user_input)
            print(f"\n[AI Coach] (Engine: {result['engine_source']})")
            print(result["response"])

        except (KeyboardInterrupt, EOFError):
            print("\nExiting AI Finance Coach. Goodbye!")
            break


def run_test_suite():
    """Runs automated verification across the core test scenarios."""
    print("\n=======================================================")
    print("   RUNNING CECS 451 PHASE 2 AUTOMATED TEST SUITE")
    print("=======================================================\n")
    populate_seed_data()

    test_cases = [
        {
            "id": "TC-1 (Safe Affordable Purchase)",
            "query": "Can I afford to spend $25 on dinner at Chipotle tonight?",
            "expected_decision": "SAFE"
        },
        {
            "id": "TC-2 (Budget Caution - Exceeds Category Limit)",
            "query": "Can I spend $70 on concert tickets this weekend?",
            "expected_decision": "CAUTION"
        },
        {
            "id": "TC-3 (High Risk - Threatens Rent/Bills)",
            "query": "Can I buy an $850 new gaming computer today?",
            "expected_decision": "NOT RECOMMENDED"
        },
        {
            "id": "TC-4 (Direct Overdraft Check)",
            "query": "Can I afford a $2000 used car right now?",
            "expected_decision": "NOT RECOMMENDED"
        },
        {
            "id": "TC-5 (Information Query - Upcoming Bills)",
            "query": "What bills are due in the next two weeks?",
            "expected_intent": "BILL_QUERY"
        }
    ]

    all_passed = True
    for tc in test_cases:
        print(f"Running {tc['id']}...")
        print(f"Query: \"{tc['query']}\"")
        res = process_user_query(tc["query"])

        if "expected_decision" in tc:
            decision = res["decision"]
            passed = (decision == tc["expected_decision"])
            status_mark = "✓ PASS" if passed else "✗ FAIL"
            print(f"Result: Decision = {decision} (Expected: {tc['expected_decision']}) -> {status_mark}")
            if not passed:
                all_passed = False
        elif "expected_intent" in tc:
            intent = res["recognized_intent"]
            passed = (intent == tc["expected_intent"])
            status_mark = "✓ PASS" if passed else "✗ FAIL"
            print(f"Result: Intent = {intent} (Expected: {tc['expected_intent']}) -> {status_mark}")
            if not passed:
                all_passed = False

        print(f"Response preview: {res['response'][:120]}...\n")

    # Test Classifier
    print("Testing NLP Transaction Classifier...")
    c_cat, c_conf, _ = classify_transaction("CSULB 49ER BOOKSTORE TEXTBOOKS")
    c_pass = (c_cat == "Books & Supplies" and c_conf >= 0.8)
    print(f"Classifier Test: 'CSULB 49ER BOOKSTORE TEXTBOOKS' -> {c_cat} ({c_conf}) -> {'✓ PASS' if c_pass else '✗ FAIL'}\n")

    if all_passed and c_pass:
        print(">>> ALL PHASE 2 VERIFICATION TESTS PASSED SUCCESSFULLY! <<<\n")
    else:
        print(">>> SOME TESTS FAILED. PLEASE INSPECT LOGS. <<<\n")


def main():
    parser = argparse.ArgumentParser(description="AI Finance Coach CLI (CECS 451 Phase 2)")
    parser.add_argument("--query", "-q", type=str, help="Process a single spending question")
    parser.add_argument("--summary", "-s", action="store_true", help="Display current financial snapshot and safe-to-spend")
    parser.add_argument("--test", "-t", action="store_true", help="Run automated test suite")
    parser.add_argument("--eval", "-e", action="store_true", help="Run Phase 3 quantitative evaluation & baseline comparison")
    parser.add_argument("--classify", "-c", type=str, help="Classify a sample transaction description")
    parser.add_argument("--reset", action="store_true", help="Reset database to default sample student data")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run interactive chat mode in terminal")

    args = parser.parse_args()

    # Ensure DB initialized
    init_db()

    if args.reset:
        populate_seed_data()
        print("Database successfully reset to default sample data.")
        return

    if args.summary:
        show_summary()
        return

    if args.classify:
        cat, conf, expl = classify_transaction(args.classify)
        print(f"\nDescription: '{args.classify}'")
        print(f"Predicted Category: {cat}")
        print(f"Confidence: {conf:.2f}")
        print(f"Explanation: {expl}\n")
        return

    if args.query:
        res = process_user_query(args.query)
        print(f"\n[AI Coach Response] (Engine: {res['engine_source']})")
        print(res["response"])
        print("\n[Structured Details]")
        print(f"Intent: {res['recognized_intent']}")
        print(f"Extracted Amount: ${res['extracted_amount'] if res['extracted_amount'] else 0.0:.2f}")
        print(f"Extracted Category: {res['extracted_category']}")
        print(f"Decision: {res['decision']}\n")
        return

    if args.test:
        run_test_suite()
        return

    if args.eval:
        report = run_full_evaluation(save_json=True)
        print_evaluation_report(report)
        return

    # Default to interactive mode if no arguments provided
    run_interactive()


if __name__ == "__main__":
    main()
