"""
AI Finance Coach - Database Management Module
Handles SQLite schema, connection management, and CRUD helpers.
"""

from datetime import datetime
import sqlite3
import os
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "finance_coach.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Creates a database connection with dictionary-like row access."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Initializes tables for accounts, transactions, bills, budgets, and chat logs."""
    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.executescript("""
    -- User Accounts / Financial Snapshot
    CREATE TABLE IF NOT EXISTS accounts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_name TEXT NOT NULL,
        checking_balance REAL NOT NULL DEFAULT 0.0,
        savings_balance REAL NOT NULL DEFAULT 0.0,
        monthly_income REAL NOT NULL DEFAULT 0.0,
        emergency_buffer REAL NOT NULL DEFAULT 200.0,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Categorized Transactions Log
    CREATE TABLE IF NOT EXISTS transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        description TEXT NOT NULL,
        amount REAL NOT NULL,
        category TEXT NOT NULL,
        is_recurring INTEGER DEFAULT 0,
        confidence REAL DEFAULT 1.0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Recurring Upcoming Obligations (Rent, Subscriptions, Utilities)
    CREATE TABLE IF NOT EXISTS recurring_bills (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        amount REAL NOT NULL,
        due_day_of_month INTEGER NOT NULL,
        category TEXT NOT NULL,
        is_autopay INTEGER DEFAULT 1,
        frequency TEXT DEFAULT 'monthly'
    );

    -- Adaptive Monthly Category Budgets
    CREATE TABLE IF NOT EXISTS budget_categories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        category TEXT UNIQUE NOT NULL,
        monthly_budget REAL NOT NULL,
        current_spent REAL NOT NULL DEFAULT 0.0
    );

    -- Audit & Context History for Conversational AI
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_query TEXT NOT NULL,
        recognized_intent TEXT NOT NULL,
        extracted_amount REAL,
        extracted_category TEXT,
        recommendation_status TEXT,
        coach_response TEXT NOT NULL,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    conn.commit()
    conn.close()


def get_account_summary(db_path: str = DB_PATH) -> Dict[str, Any]:
    """Retrieves the primary account summary."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM accounts LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    if row:
        return dict(row)
    return {
        "user_name": "Demo Student",
        "checking_balance": 1450.0,
        "savings_balance": 800.0,
        "monthly_income": 1800.0,
        "emergency_buffer": 200.0
    }


def get_all_transactions(limit: int = 50, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves recent transactions sorted by date descending."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM transactions ORDER BY date DESC, id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_upcoming_bills(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves all recurring bills."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM recurring_bills ORDER BY due_day_of_month ASC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_budget_categories(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves budget limits and actual spending by category."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM budget_categories ORDER BY monthly_budget DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def log_chat_interaction(
    query: str,
    intent: str,
    amount: Optional[float],
    category: Optional[str],
    status: str,
    response: str,
    db_path: str = DB_PATH
) -> int:
    """Logs an AI coach interaction for session context and evaluation."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO chat_history (
            user_query, recognized_intent, extracted_amount, extracted_category, recommendation_status, coach_response
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (query, intent, amount, category, status, response)
    )
    conn.commit()
    inserted_id = cursor.lastrowid
    conn.close()
    return inserted_id or 0


def record_transaction(
    description: str,
    amount: float,
    category: str,
    confidence: float = 1.0,
    tx_date: Optional[str] = None,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """
    Records a new transaction, deducts the amount from checking balance,
    and increments current_spent for the matching budget category.
    """
    if amount <= 0:
        raise ValueError("Transaction amount must be positive.")

    date_str = tx_date or datetime.now().date().isoformat()
    clean_desc = description.strip().upper()
    rounded_amt = round(float(amount), 2)

    conn = get_connection(db_path)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO transactions (date, description, amount, category, confidence)
        VALUES (?, ?, ?, ?, ?)
        """,
        (date_str, clean_desc, rounded_amt, category, round(float(confidence), 2))
    )
    tx_id = cursor.lastrowid

    cursor.execute(
        """
        UPDATE accounts
        SET checking_balance = ROUND(checking_balance - ?, 2),
            updated_at = CURRENT_TIMESTAMP
        WHERE id = (SELECT id FROM accounts ORDER BY id ASC LIMIT 1)
        """,
        (rounded_amt,)
    )

    cursor.execute(
        """
        UPDATE budget_categories
        SET current_spent = ROUND(current_spent + ?, 2)
        WHERE LOWER(category) = LOWER(?)
        """,
        (rounded_amt, category)
    )

    conn.commit()
    conn.close()

    return {
        "id": tx_id,
        "date": date_str,
        "description": clean_desc,
        "amount": rounded_amt,
        "category": category,
        "confidence": round(float(confidence), 2)
    }


def record_deposit(
    description: str,
    amount: float,
    tx_date: Optional[str] = None,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """Records an incoming deposit and adds it to the checking balance."""
    if amount <= 0:
        raise ValueError("Deposit amount must be positive.")

    date_str = tx_date or datetime.now().date().isoformat()
    clean_desc = description.strip().upper()
    rounded_amt = round(float(amount), 2)

    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO transactions (date, description, amount, category, confidence)
        VALUES (?, ?, ?, ?, ?)
        """,
        (date_str, clean_desc, rounded_amt, "Income", 1.0)
    )
    tx_id = cursor.lastrowid

    cursor.execute(
        """
        UPDATE accounts
        SET checking_balance = ROUND(checking_balance + ?, 2),
            updated_at = CURRENT_TIMESTAMP
        WHERE id = (SELECT id FROM accounts ORDER BY id ASC LIMIT 1)
        """,
        (rounded_amt,)
    )

    conn.commit()
    conn.close()

    return {
        "id": tx_id,
        "date": date_str,
        "description": clean_desc,
        "amount": rounded_amt,
        "category": "Income",
        "confidence": 1.0
    }


def add_recurring_bill(
    title: str,
    amount: float,
    due_day_of_month: int,
    category: str,
    db_path: str = DB_PATH
) -> Dict[str, Any]:
    """Adds a monthly bill to the recurring obligations list."""
    if amount <= 0:
        raise ValueError("Bill amount must be positive.")
    if not 1 <= due_day_of_month <= 31:
        raise ValueError("Bill due day must be between 1 and 31.")
    if not title.strip() or not category.strip():
        raise ValueError("Bill title and category are required.")

    rounded_amt = round(float(amount), 2)
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO recurring_bills (title, amount, due_day_of_month, category, frequency)
        VALUES (?, ?, ?, ?, ?)
        """,
        (title.strip(), rounded_amt, due_day_of_month, category, "monthly")
    )
    bill_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return {
        "id": bill_id,
        "title": title.strip(),
        "amount": rounded_amt,
        "due_day_of_month": due_day_of_month,
        "category": category,
        "frequency": "monthly"
    }
