"""
AI Finance Coach - Conversational AI Engine & LLM Integration
Handles Intent Recognition, Entity Extraction, Financial Grounding,
Prompt Orchestration, External LLM API calls, and Local Reasoning Fallback.
"""

import os
import re
import json
import urllib.request
import urllib.error
from typing import Dict, Any, Optional, Tuple

from src.database import add_recurring_bill, log_chat_interaction, record_deposit, DB_PATH
from src.financial_engine import get_financial_snapshot, evaluate_purchase
from src.classifier import classify_transaction

# Category alias mapping for natural language entity extraction
CATEGORY_KEYWORDS = {
    "Dining Out": ["dinner", "lunch", "breakfast", "coffee", "starbucks", "chipotle", "eating out", "food", "restaurant", "burger", "boba", "sushi", "takeout", "uber eats", "doordash"],
    "Groceries": ["groceries", "grocery", "trader joe's", "trader joes", "ralphs", "market", "snacks", "produce", "costco"],
    "Books & Supplies": ["book", "books", "textbook", "textbooks", "supplies", "course", "chegg", "pearson", "notebook", "calculator"],
    "Transportation": ["gas", "fuel", "chevron", "shell", "uber", "lyft", "transit", "parking", "bus fare", "metro"],
    "Entertainment": ["game", "games", "gaming", "steam", "movie", "amc", "concert", "tickets", "ticket", "club", "party", "festival", "netflix"],
    "Shopping": ["clothes", "shoes", "jacket", "shirt", "target", "amazon", "electronics", "gadget", "headphones", "laptop", "airpods", "shopping", "hoodie"],
    "Personal Care": ["gym", "haircut", "barber", "skincare", "pharmacy", "medicine", "sephora"]
}


def extract_entities(user_text: str) -> Tuple[Optional[float], Optional[str]]:
    """
    Extracts purchase amount and candidate category from user text.
    """
    text = user_text.lower()

    # 1. Extract Amount: Matches $50, $50.00, $800,000, 50 dollars, etc.
    amount = None
    amount_pattern = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
    dollar_match = re.search(rf"\$\s*({amount_pattern})", text)
    if dollar_match:
        amount = float(dollar_match.group(1).replace(",", ""))
    else:
        num_match = re.search(rf"({amount_pattern})\s*(?:dollars|bucks)", text)
        if num_match:
            amount = float(num_match.group(1).replace(",", ""))
        else:
            # Fallback: find any standalone number that looks like a cost
            cost_match = re.search(
                rf"(?:cost|spend|pay|for|buy)\s+(?:about\s+)?({amount_pattern})",
                text
            )
            if cost_match:
                amount = float(cost_match.group(1).replace(",", ""))

    # 2. Extract Category
    category = None
    for cat_name, keywords in CATEGORY_KEYWORDS.items():
        if any(_has_phrase(text, kw) for kw in keywords):
            category = cat_name
            break

    # If no category keyword was hit but we have text, run classifier
    if not category and amount:
        predicted_cat, conf, _ = classify_transaction(user_text)
        if conf >= 0.70:
            category = predicted_cat

    return amount, category


def _has_phrase(text: str, phrase: str) -> bool:
    """Matches a word or phrase using word boundaries to avoid substring collisions."""
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


def recognize_intent(user_text: str, amount: Optional[float]) -> str:
    """
    Identifies the user's conversational intent:
    - AFFORDABILITY_CHECK: Inquiries about purchasing something
    - BUDGET_QUERY: Questions about remaining balances or category limits
    - BILL_QUERY: Questions about upcoming bills or obligations
    - SAVINGS_ADVICE: Broad financial guidance and savings questions
    - GENERAL: Greetings and general inquiries
    """
    text = user_text.lower()
    normalized = " ".join(re.sub(r"-+", " ", text).split())

    action_words = ["add", "log", "record", "create", "track", "set up"]
    has_action = any(_has_phrase(normalized, word) for word in action_words)
    has_bill = any(_has_phrase(normalized, word) for word in ["bill", "bills", "subscription", "subscriptions", "recurring"])

    if (
        (
            has_action
            and any(_has_phrase(normalized, word) for word in ["deposit", "paycheck", "pay check", "cheque", "check"])
        )
        or bool(re.match(r"^(?:please\s+)?deposit\b", normalized))
    ):
        return "LOG_DEPOSIT"

    if (has_action and has_bill) or (_has_phrase(normalized, "new") and has_bill):
        return "ADD_RECURRING_BILL"

    if amount is not None or any(_has_phrase(normalized, w) for w in ["afford", "can i buy", "should i buy", "can i spend", "purchase", "get this"]):
        return "AFFORDABILITY_CHECK"

    if any(_has_phrase(normalized, w) for w in ["bill", "bills", "rent", "due", "recurring", "subscription", "subscriptions"]):
        return "BILL_QUERY"

    if any(_has_phrase(normalized, w) for w in ["budget", "safe to spend", "spending money", "how much left", "balance", "remaining"]):
        return "BUDGET_QUERY"

    if any(_has_phrase(normalized, w) for w in ["save", "saving", "emergency fund", "debt", "invest", "advice", "tip"]):
        return "SAVINGS_ADVICE"

    return "GENERAL"


def _extract_due_day(user_text: str) -> Optional[int]:
    """Extracts a recurring bill's day of the month."""
    match = re.search(
        r"\b(?:due(?:\s+on)?|on)\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b",
        user_text.lower()
    )
    return int(match.group(1)) if match else None


def _extract_bill_title(user_text: str) -> str:
    """Removes request, amount, and due-date wording to find the bill name."""
    text = user_text.lower()
    text = re.sub(
        r"\b(?:due(?:\s+on)?|on)\s+(?:the\s+)?\d{1,2}(?:st|nd|rd|th)?\b.*$",
        " ",
        text
    )
    text = re.sub(r"\$?\s*\d+(?:\.\d{1,2})?\s*(?:dollars|bucks)?", " ", text)
    text = re.sub(
        r"\b(?:please|can|could|would|you|i|need|want|to|my|a|an|the|new|add|log|record|create|track|set|up|"
        r"bill|bills|subscription|subscriptions|recurring|monthly|due|for|on)\b",
        " ",
        text
    )
    return " ".join(text.strip(" \t\r\n.,!?").split()).title()


def call_llm_api(prompt_system: str, prompt_user: str) -> Optional[str]:
    """
    Calls an OpenAI-compatible API endpoint using Python standard library urllib.
    Reads credentials safely from OPENAI_API_KEY environment variable.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None

    api_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": prompt_user}
        ],
        "temperature": 0.4,
        "max_tokens": 350
    }

    try:
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            return res_data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        # Fall back to local grounded synthesizer
        return None


def generate_local_grounded_response(
    intent: str,
    user_query: str,
    amount: Optional[float],
    category: Optional[str],
    eval_result: Optional[Dict[str, Any]],
    snapshot: Dict[str, Any]
) -> str:
    """
    Deterministic rule-grounded response synthesizer.
    Guarantees reliable, context-aware responses without requiring external API keys.
    """
    safe_spend = snapshot["safe_to_spend"]
    checking = snapshot["checking_balance"]
    bills_total = snapshot["upcoming_bills_total"]
    bills = snapshot["upcoming_bills_14d"]

    if intent == "AFFORDABILITY_CHECK":
        if not eval_result or amount is None:
            return (
                "I'd love to help you check whether that purchase fits your budget! "
                "Could you tell me how much it costs (e.g., 'Can I afford a $60 dinner tonight?')?"
            )

        decision = eval_result["decision"]
        amt = eval_result["amount"]
        cat = eval_result["category"]
        safe_after = eval_result["safe_to_spend_after"]
        rationale = eval_result["rationale"]
        tradeoff = eval_result["tradeoff_suggestion"]

        if decision == "SAFE":
            return (
                f"**Verdict: Yes, you can afford this! ({decision})**\n\n"
                f"- **Purchase**: ${amt:.2f} for {cat}\n"
                f"- **Safe-to-Spend**: Drops from ${safe_spend:.2f} to **${safe_after:.2f}**\n"
                f"- **Safety Buffer**: Fully protected (${snapshot['emergency_buffer']:.2f} untouched)\n"
                f"- **Bills Covered**: ${bills_total:.2f} in upcoming 14-day bills remain secured.\n\n"
                f"{rationale}\n\n"
                f"*Coach Tip: {tradeoff}*"
            )
        elif decision == "CAUTION":
            return (
                f"**Verdict: Caution / Proceed with Care ({decision})**\n\n"
                f"- **Purchase**: ${amt:.2f} for {cat}\n"
                f"- **Reasoning**: {rationale}\n"
                f"- **Impact**: You will have ${max(0.0, safe_after):.2f} left in true discretionary funds.\n\n"
                f"*Coach Recommendation: {tradeoff}*"
            )
        else:  # NOT RECOMMENDED
            return (
                f"**Verdict: Not Recommended Right Now ({decision})**\n\n"
                f"- **Purchase**: ${amt:.2f} for {cat}\n"
                f"- **Reasoning**: {rationale}\n"
                f"- **Financial Conflict**: You currently have ${bills_total:.2f} due in upcoming bills before your next major deposit.\n\n"
                f"*Coach Recommendation: {tradeoff}*"
            )

    elif intent == "BUDGET_QUERY":
        cat_summaries = []
        for c in snapshot["categories"][:4]:
            cat_summaries.append(f"• **{c['category']}**: ${c['remaining']:.2f} remaining (${c['current_spent']:.2f} spent of ${c['monthly_budget']:.2f})")
        cat_text = "\n".join(cat_summaries)

        return (
            f"Here is your current budget status:\n\n"
            f"• **Liquid Checking Balance**: ${checking:.2f}\n"
            f"• **Discretionary Safe-to-Spend**: **${safe_spend:.2f}** (after locking in bills and emergency buffer)\n"
            f"• **Upcoming Bills (next 14 days)**: ${bills_total:.2f}\n\n"
            f"**Category Breakdowns**:\n{cat_text}\n\n"
            f"*Tip: Your Safe-to-Spend is the actual unallocated cash you can spend without risking bills or overdrafts!*"
        )

    elif intent == "BILL_QUERY":
        if not bills:
            return (
                f"Good news! You have no recurring bills scheduled in the next 14 days. "
                f"Your checking balance is ${checking:.2f} with ${safe_spend:.2f} in safe-to-spend."
            )
        bill_lines = []
        for b in bills:
            bill_lines.append(f"• **{b['title']}**: ${b['amount']:.2f} — {b['formatted_due']} ({b['category']})")
        bill_text = "\n".join(bill_lines)

        return (
            f"You have **{len(bills)} recurring obligations** totaling **${bills_total:.2f}** due over the next 14 days:\n\n"
            f"{bill_text}\n\n"
            f"The system has already reserved ${bills_total:.2f} from your checking balance so you won't accidentally spend it!"
        )

    elif intent == "SAVINGS_ADVICE":
        return (
            f"Great financial question! Here are personalized tips based on your profile:\n\n"
            f"1. **Your Current Cushion**: You have ${snapshot['savings_balance']:.2f} in savings and a ${snapshot['emergency_buffer']:.2f} checking safety floor.\n"
            f"2. **Highest Spending Category**: Dining Out is currently at ${(snapshot['categories'][0]['current_spent'] if snapshot['categories'] else 0):.2f}. Cooking just 2 extra meals a week can save roughly $40–$60 weekly.\n"
            f"3. **Micro-Savings Rule**: Since your safe-to-spend is ${safe_spend:.2f}, consider sweeping $25 of that directly into your high-yield savings account this week!\n\n"
            f"*Remember: Small consistent transfers build lasting financial momentum.*"
        )

    else:
        return (
            "Hello! I am your AI Finance Coach. I help you make smart, confident spending decisions "
            "before you swipe your card.\n\n"
            "Try asking me:\n"
            "• *'Can I afford a $45 dinner tonight?'*\n"
            "• *'Can I buy an $80 video game?'*\n"
            "• *'How much safe-to-spend money do I have left?'*\n"
            "• *'What bills are coming up in the next two weeks?'*\n"
            "• *'Log a $500 check deposit.'*\n"
            "• *'Add a $45 monthly internet bill due on the 15th.'*"
        )


def process_user_query(user_query: str, db_path: str = DB_PATH) -> Dict[str, Any]:
    """
    Main AI Orchestrator:
    1. Extracts entities (amount, category)
    2. Identifies user intent
    3. Executes deterministic financial calculations
    4. Formulates grounded prompt
    5. Dispatches to external LLM (or executes local reasoning fallback)
    6. Logs interaction for evaluation
    """
    amount, category = extract_entities(user_query)
    intent = recognize_intent(user_query, amount)
    if intent == "LOG_DEPOSIT":
        category = "Income"

    snapshot = get_financial_snapshot(db_path)

    eval_result = None
    action_result = None
    # Apply confirmed logging requests before composing the response.
    if intent == "AFFORDABILITY_CHECK" and amount is not None:
        eval_result = evaluate_purchase(amount, category, db_path)
    elif intent == "LOG_DEPOSIT" and amount is not None and amount > 0:
        description = "Check deposit" if _has_phrase(user_query.lower(), "check") else "Income deposit"
        action_result = record_deposit(description, amount, db_path=db_path)
        snapshot = get_financial_snapshot(db_path)
    elif intent == "ADD_RECURRING_BILL":
        bill_title = _extract_bill_title(user_query)
        due_day = _extract_due_day(user_query)
        if amount is not None and amount > 0 and due_day is not None and 1 <= due_day <= 31 and bill_title:
            bill_category, _, _ = classify_transaction(bill_title)
            category = bill_category
            action_result = add_recurring_bill(
                bill_title, amount, due_day, bill_category, db_path=db_path
            )
            snapshot = get_financial_snapshot(db_path)

    decision_status = eval_result["decision"] if eval_result else (
        "UPDATED" if action_result else "NEEDS_INFO" if intent in ["LOG_DEPOSIT", "ADD_RECURRING_BILL"] else "INFO"
    )

    # Try external LLM API if configured
    llm_response = None
    if intent not in ["LOG_DEPOSIT", "ADD_RECURRING_BILL"] and os.environ.get("OPENAI_API_KEY"):
        system_prompt = (
            "You are an empathetic, proactive AI Personal Finance Coach for college students and young adults. "
            "Your role is to guide the user on day-to-day spending decisions and build healthy financial habits. "
            "CRITICAL RULES:\n"
            "1. NEVER hallucinate or re-calculate balances. Always use the EXACT numbers provided in the Grounded Financial State.\n"
            "2. State the verdict clearly (Safe, Caution, or Not Recommended).\n"
            "3. Explain the trade-offs and suggest one practical alternative if money is tight.\n"
            "4. Keep your answer concise (under 150 words), encouraging, and realistic for a college student."
        )

        grounded_context = {
            "user_query": user_query,
            "intent": intent,
            "snapshot": {
                "checking_balance": snapshot["checking_balance"],
                "upcoming_bills_total": snapshot["upcoming_bills_total"],
                "emergency_buffer": snapshot["emergency_buffer"],
                "safe_to_spend": snapshot["safe_to_spend"]
            },
            "evaluation": eval_result
        }

        user_prompt = f"Grounded Financial State:\n{json.dumps(grounded_context, indent=2)}\n\nPlease respond to the user query: '{user_query}'"
        llm_response = call_llm_api(system_prompt, user_prompt)

    # Use local grounded generator if LLM was unavailable or not configured
    source = "External LLM (OpenAI API)" if llm_response else "Deterministic Grounded AI Engine"
    if intent == "LOG_DEPOSIT":
        if action_result:
            final_response = (
                f"Logged your **{action_result['description'].lower()}** of **${action_result['amount']:.2f}**. "
                f"Your checking balance is now **${snapshot['checking_balance']:.2f}**."
            )
        else:
            final_response = "What is the deposit amount? For example, *'Log a $500 check deposit.'*"
    elif intent == "ADD_RECURRING_BILL":
        if action_result:
            final_response = (
                f"Added **{action_result['title']}** as a monthly bill for **${action_result['amount']:.2f}**, "
                f"due on day {action_result['due_day_of_month']} ({action_result['category']}). "
                "It is now included in your upcoming bills and Safe-to-Spend calculations."
            )
        elif amount is None or amount <= 0:
            final_response = "What is the bill amount? For example, *'Add a $45 monthly internet bill due on the 15th.'*"
        elif _extract_due_day(user_query) is None or not 1 <= (_extract_due_day(user_query) or 0) <= 31:
            final_response = "What day of the month is this bill due (1–31)? For example, *'Add a $45 monthly internet bill due on the 15th.'*"
        elif not _extract_bill_title(user_query):
            final_response = "What is the bill for? For example, *'Add a $45 monthly internet bill due on the 15th.'*"
        else:
            final_response = "I couldn't add that bill. Please include its name, a positive amount, and a due day from 1 to 31."
    else:
        final_response = llm_response if llm_response else generate_local_grounded_response(
            intent, user_query, amount, category, eval_result, snapshot
        )

    # Log to SQLite
    log_chat_interaction(
        query=user_query,
        intent=intent,
        amount=amount,
        category=category,
        status=decision_status,
        response=final_response,
        db_path=db_path
    )

    return {
        "user_query": user_query,
        "recognized_intent": intent,
        "extracted_amount": amount,
        "extracted_category": category,
        "decision": decision_status,
        "evaluation_details": eval_result,
        "database_updated": action_result is not None,
        "engine_source": source,
        "response": final_response
    }


if __name__ == "__main__":
    from pprint import pprint
    res = process_user_query("Can I afford to spend $65 on a concert ticket tonight?")
    pprint(res)
