"""
AI Finance Coach - Seed Data Generator
Generates realistic college student transaction history, recurring bills,
and budget profiles for testing and demonstration.
"""

from datetime import datetime, timedelta
from src.database import get_connection, init_db, DB_PATH


def populate_seed_data(db_path: str = DB_PATH) -> None:
    """Populates the database with realistic baseline student financial records."""
    init_db(db_path)
    conn = get_connection(db_path)
    cursor = conn.cursor()

    # Clear existing data to ensure clean state
    cursor.execute("DELETE FROM accounts")
    cursor.execute("DELETE FROM transactions")
    cursor.execute("DELETE FROM recurring_bills")
    cursor.execute("DELETE FROM budget_categories")
    cursor.execute("DELETE FROM chat_history")

    # 1. Insert Profile / Account
    cursor.execute(
        """
        INSERT INTO accounts (user_name, checking_balance, savings_balance, monthly_income, emergency_buffer)
        VALUES (?, ?, ?, ?, ?)
        """,
        ("Alex (CSULB Student)", 1450.00, 800.00, 1800.00, 250.00)
    )

    # 2. Insert Recurring Bills
    # Set due days relative to today so the 14-day window demo remains consistent year-round
    today = datetime.now()
    base_date = today.date()

    bills = [
        ("Apartment Rent & Utilities Share", 650.00, (base_date + timedelta(days=12)).day, "Rent & Housing", 1),
        ("Campus WiFi Share", 30.00, (base_date + timedelta(days=4)).day, "Utilities", 1),
        ("Mint Mobile Student Plan", 35.00, (base_date + timedelta(days=6)).day, "Utilities", 1),
        ("Spotify Premium Student", 5.99, (base_date + timedelta(days=9)).day, "Entertainment", 1),
        ("Gym / Rec Center Pass", 25.00, (base_date + timedelta(days=15)).day, "Personal Care", 1),
        ("Apple iCloud Storage", 2.99, (base_date + timedelta(days=17)).day, "Utilities", 1),
    ]

    for title, amt, due_day, cat, autopay in bills:
        cursor.execute(
            """
            INSERT INTO recurring_bills (title, amount, due_day_of_month, category, is_autopay)
            VALUES (?, ?, ?, ?, ?)
            """,
            (title, amt, due_day, cat, autopay)
        )

    # 3. Insert Historical Student Transactions
    sample_txs = [
        ((base_date - timedelta(days=1)).isoformat(), "TRADER JOES #112 LONG BEACH", 46.80, "Groceries", 0.98),
        ((base_date - timedelta(days=1)).isoformat(), "STARBUCKS STORE 08492", 6.85, "Dining Out", 0.99),
        ((base_date - timedelta(days=2)).isoformat(), "CHIPOTLE ONLINE ORDER", 14.25, "Dining Out", 0.95),
        ((base_date - timedelta(days=3)).isoformat(), "CSULB 49ER BOOKSTORE", 78.50, "Books & Supplies", 0.96),
        ((base_date - timedelta(days=4)).isoformat(), "CHEVRON 0341 GAS STATION", 38.00, "Transportation", 0.97),
        ((base_date - timedelta(days=5)).isoformat(), "TARGET CAMPUS COMMONS", 27.60, "Shopping", 0.91),
        ((base_date - timedelta(days=6)).isoformat(), "IN-N-OUT BURGER LONG BEACH", 11.45, "Dining Out", 0.96),
        ((base_date - timedelta(days=7)).isoformat(), "RALPHS GROCERY #0412", 34.10, "Groceries", 0.94),
        ((base_date - timedelta(days=8)).isoformat(), "PANDA EXPRESS CSULB", 12.30, "Dining Out", 0.95),
        ((base_date - timedelta(days=10)).isoformat(), "AMAZON.COM*COURSE TEXTBOOK", 44.95, "Books & Supplies", 0.92),
        ((base_date - timedelta(days=11)).isoformat(), "AMC THEATRES MOVIE TICKET", 16.50, "Entertainment", 0.93),
        ((base_date - timedelta(days=13)).isoformat(), "7-ELEVEN SNACKS & DRINKS", 6.75, "Groceries", 0.88),
    ]

    for tx_date, desc, amt, cat, conf in sample_txs:
        cursor.execute(
            """
            INSERT INTO transactions (date, description, amount, category, confidence)
            VALUES (?, ?, ?, ?, ?)
            """,
            (tx_date, desc, amt, cat, conf)
        )

    # 4. Insert Adaptive Category Budgets & Calculate Current Spent
    category_limits = {
        "Dining Out": 180.00,
        "Groceries": 240.00,
        "Books & Supplies": 150.00,
        "Transportation": 120.00,
        "Shopping": 100.00,
        "Entertainment": 75.00,
    }

    # Sum up current spent from sample txs
    spent_by_category = {}
    for _, _, amt, cat, _ in sample_txs:
        spent_by_category[cat] = spent_by_category.get(cat, 0.0) + amt

    for cat, monthly_limit in category_limits.items():
        curr_spent = round(spent_by_category.get(cat, 0.0), 2)
        cursor.execute(
            """
            INSERT INTO budget_categories (category, monthly_budget, current_spent)
            VALUES (?, ?, ?)
            """,
            (cat, monthly_limit, curr_spent)
        )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    populate_seed_data()
    print("Seed data successfully populated!")
