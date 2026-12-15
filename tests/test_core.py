"""
AI Finance Coach - Unit & Integration Test Suite
Verifies core algorithms, financial mathematics, and NLP classifiers.
"""

import unittest
import os
import sqlite3
import tempfile

from src.database import init_db, get_connection, record_transaction
from src.seed_data import populate_seed_data
from src.classifier import classify_transaction, clean_text
from src.financial_engine import get_financial_snapshot, evaluate_purchase
from src.ai_coach import extract_entities, recognize_intent, process_user_query
from eval.evaluate import run_full_evaluation


class TestFinanceCoachCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create a temporary database for isolated testing."""
        cls.temp_db_fd, cls.temp_db_path = tempfile.mkstemp(suffix=".db")
        populate_seed_data(cls.temp_db_path)

    @classmethod
    def tearDownClass(cls):
        os.close(cls.temp_db_fd)
        if os.path.exists(cls.temp_db_path):
            os.remove(cls.temp_db_path)

    def test_database_initialization(self):
        """Verify tables are created and populated properly."""
        conn = get_connection(self.temp_db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM accounts")
        self.assertGreater(cursor.fetchone()[0], 0)

        cursor.execute("SELECT COUNT(*) FROM transactions")
        self.assertGreater(cursor.fetchone()[0], 5)

        cursor.execute("SELECT COUNT(*) FROM recurring_bills")
        self.assertGreater(cursor.fetchone()[0], 3)
        conn.close()

    def test_nlp_transaction_classifier(self):
        """Verify rule-based + NLP keyword classification."""
        test_samples = [
            ("TRADER JOES #102 GROCERY", "Groceries"),
            ("STARBUCKS COFFEE LONG BEACH", "Dining Out"),
            ("CHEVRON 0492 GAS", "Transportation"),
            ("CSULB 49ER BOOKSTORE TEXTBOOKS", "Books & Supplies"),
            ("SPOTIFY USA MONTHLY", "Entertainment"),
            ("APARTMENT LEASING RENT", "Rent & Housing"),
            ("MINT MOBILE PHONE PLAN", "Utilities"),
            ("MAIN ST BARBER SHOP", "Personal Care"),
        ]
        for desc, expected_cat in test_samples:
            cat, conf, expl = classify_transaction(desc)
            self.assertEqual(cat, expected_cat, f"Failed for '{desc}': got {cat}, expected {expected_cat}")
            self.assertGreaterEqual(conf, 0.70)

        # Ensure word-boundary protection prevents false substring hits ('gas' inside 'vegas')
        vegas_cat, _, _ = classify_transaction("LAS VEGAS HOTEL RESERVATION")
        self.assertNotEqual(vegas_cat, "Transportation")

        # Ensure hyphenated merchants preserve hyphens ('7-eleven')
        seven_eleven_cat, _, _ = classify_transaction("7-ELEVEN SNACKS & DRINKS")
        self.assertEqual(seven_eleven_cat, "Groceries")

    def test_financial_engine_calculations(self):
        """Verify deterministic financial snapshot math."""
        snapshot = get_financial_snapshot(self.temp_db_path)
        self.assertEqual(snapshot["checking_balance"], 1450.00)
        self.assertEqual(snapshot["emergency_buffer"], 250.00)
        self.assertGreater(snapshot["upcoming_bills_total"], 0.0)

        # Discretionary Safe-to-Spend formula: Checking - Upcoming Bills - Buffer
        expected_safe = max(0.0, snapshot["checking_balance"] - snapshot["upcoming_bills_total"] - snapshot["emergency_buffer"])
        self.assertAlmostEqual(snapshot["safe_to_spend"], expected_safe, places=2)

    def test_purchase_evaluation_logic(self):
        """Verify the 3 decision tiers: SAFE, CAUTION, NOT RECOMMENDED."""
        # Scenario 1: Small $20 coffee/food -> SAFE
        res_safe = evaluate_purchase(20.0, "Dining Out", self.temp_db_path)
        self.assertEqual(res_safe["decision"], "SAFE")
        self.assertEqual(res_safe["status_code"], "APPROVED")

        # Scenario 2: $70 ticket (exceeds remaining entertainment budget) -> CAUTION
        res_caution = evaluate_purchase(70.0, "Entertainment", self.temp_db_path)
        self.assertIn(res_caution["decision"], ["CAUTION", "NOT RECOMMENDED"])

        # Scenario 3: $800 purchase (violates bill coverage or buffer) -> NOT RECOMMENDED
        res_rejected = evaluate_purchase(800.0, "Shopping", self.temp_db_path)
        self.assertEqual(res_rejected["decision"], "NOT RECOMMENDED")

        # Scenario 4: $2500 purchase (exceeds total balance -> Overdraft) -> NOT RECOMMENDED
        res_overdraft = evaluate_purchase(2500.0, "Shopping", self.temp_db_path)
        self.assertEqual(res_overdraft["decision"], "NOT RECOMMENDED")
        self.assertEqual(res_overdraft["status_code"], "OVERDRAFT_RISK")

    def test_nlu_intent_and_entity_extraction(self):
        """Verify extraction of dollar amounts, categories, and conversational intent."""
        # Amount extraction
        amt1, cat1 = extract_entities("Can I spend $45 on dinner tonight?")
        self.assertEqual(amt1, 45.0)
        self.assertEqual(cat1, "Dining Out")

        amt2, cat2 = extract_entities("Should I buy this 80 dollars jacket?")
        self.assertEqual(amt2, 80.0)
        self.assertEqual(cat2, "Shopping")

        # Intent recognition
        self.assertEqual(recognize_intent("Can I afford a $30 lunch?", 30.0), "AFFORDABILITY_CHECK")
        self.assertEqual(recognize_intent("What bills are coming up?", None), "BILL_QUERY")
        self.assertEqual(recognize_intent("How much safe spending money do I have left?", None), "BUDGET_QUERY")
        self.assertEqual(recognize_intent("How much safe-to-spend money do I have left?", None), "BUDGET_QUERY")
        self.assertEqual(recognize_intent("What is my current checking balance?", None), "BUDGET_QUERY")
        self.assertEqual(recognize_intent("How do I save more money?", None), "SAVINGS_ADVICE")

    def test_end_to_end_ai_processing(self):
        """Verify full pipeline execution and response generation."""
        res = process_user_query("Can I buy a $35 book for my class?", self.temp_db_path)
        self.assertEqual(res["recognized_intent"], "AFFORDABILITY_CHECK")
        self.assertEqual(res["extracted_amount"], 35.0)
        self.assertIsNotNone(res["response"])
        self.assertTrue(len(res["response"]) > 20)

    def test_record_transaction_updates_balances(self):
        """Verify recording a transaction updates checking balance and category spend."""
        before = get_financial_snapshot(self.temp_db_path)
        dining_before = next(c["current_spent"] for c in before["categories"] if c["category"] == "Dining Out")

        tx = record_transaction("CHIPOTLE TEST ORDER", 15.00, "Dining Out", 0.95, db_path=self.temp_db_path)
        self.assertEqual(tx["amount"], 15.00)

        after = get_financial_snapshot(self.temp_db_path)
        dining_after = next(c["current_spent"] for c in after["categories"] if c["category"] == "Dining Out")

        self.assertAlmostEqual(after["checking_balance"], before["checking_balance"] - 15.00, places=2)
        self.assertAlmostEqual(dining_after, dining_before + 15.00, places=2)

    def test_phase3_evaluation_suite(self):
        """Verify the Phase 3 benchmark suite runs and outperforms baselines."""
        report = run_full_evaluation(save_json=False)
        clf = report["transaction_classifier"]
        eng = report["financial_engine"]

        self.assertGreater(
            clf["proposed_classifier"]["accuracy"],
            clf["majority_baseline"]["accuracy"]
        )
        self.assertEqual(eng["engine_accuracy"], 1.0)
        self.assertGreater(eng["engine_accuracy"], eng["naive_baseline_accuracy"])


if __name__ == "__main__":
    unittest.main()
