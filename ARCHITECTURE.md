# AI Finance Coach - System Architecture & Technical Specification

> **CECS 451 Term Project · Phase 2 Technical Documentation**  
> **Author**: Reuben Cherian (Documentation Lead) on behalf of Team 4  
> **Date**: Fall 2026

---

## 1. Architectural Philosophy: Deterministic Grounded RAG

A critical vulnerability of generative Large Language Models in fintech is **financial hallucination**—generating plausible-sounding numbers, miscalculating arithmetic balances, or approving unaffordable expenditures.

To eliminate this vulnerability while retaining conversational empathy, AI Finance Coach employs a **Deterministic Grounded Retrieval-Augmented Generation (RAG)** architecture:

```
[ User Natural Language Query ]
               |
               v
   [ Natural Language Understanding ]
   • Extract Dollar Amount ($XX.XX)
   • Extract Spending Category
   • Classify Intent (Affordability, Bills, Budget, Advice)
               |
               v
   [ Deterministic Financial Engine ] <-- [ SQLite State: Balances, Bills, Budgets ]
   • Compute Safe-to-Spend
   • Project 14-Day Bill Obligations
   • Evaluate Decision Matrix (SAFE, CAUTION, NOT RECOMMENDED)
               |
               v
   [ Grounded Context Formulator ]
   • Injects exact verified balances & constraints into prompt
               |
               v
   [ AI Reasoning / Response Synthesizer ]
   • External LLM (OpenAI API) OR Local Grounded Synthesizer
               |
               v
   [ Actionable, Empathetic Student Advice ]
```

### Core Design Rules
1. **Math Never Runs in the LLM**: All balances, remaining limits, and bill totals are calculated strictly by deterministic Python algorithms.
2. **Strict Grounding**: The LLM is restricted via prompt instructions to explain only the numbers injected into its context.
3. **Graceful Zero-Dependency Fallback**: The system operates with full functionality offline using a local deterministic reasoning synthesizer if no external API key is present.

---

## 2. Mathematical Models & Decision State Machine

### 2.1 The Discretionary Safe-to-Spend Formula

Traditional apps show total checking account balance, which tricks users into spending money already committed to future bills. AI Finance Coach isolates the true liquid discretionary reserve:

$$\text{Safe-to-Spend} = \max\left(0, B_{\text{checking}} - \sum_{i=1}^{n} \text{Bill}_i^{(14d)} - B_{\text{buffer}}\right)$$

Where:
- $B_{\text{checking}}$: Current liquid balance in checking.
- $\sum \text{Bill}_i^{(14d)}$: Sum of all recurring obligations (rent, WiFi, utilities, student subscriptions) due within the next 14 calendar days.
- $B_{\text{buffer}}$: Emergency safety buffer ($250.00) designed to prevent accidental zero-balance triggers.

### 2.2 Decision Matrix & Evaluation States

When evaluating a proposed purchase of amount $P$ in category $C$:

```mermaid
flowchart TD
    Start([Proposed Purchase P in Category C]) --> Q1{P > Checking Balance?}
    Q1 -- Yes --> S1["OVERDRAFT_RISK<br>Decision: NOT RECOMMENDED<br>Direct account overdraft"]
    Q1 -- No --> Q2{P > Checking - Upcoming Bills?}
    Q2 -- Yes --> S2["BILLS_AT_RISK<br>Decision: NOT RECOMMENDED<br>Depletes funds reserved for scheduled bills"]
    Q2 -- No --> Q3{P > Safe-to-Spend?}
    Q3 -- Yes --> S3["BUFFER_DEPLETION<br>Decision: CAUTION<br>Permissible, but encroaches on safety buffer"]
    Q3 -- No --> Q4{P > Category Remaining?}
    Q4 -- Yes --> S4["CATEGORY_OVER_BUDGET<br>Decision: CAUTION<br>Cash allows it, but exceeds category monthly target"]
    Q4 -- No --> S5["APPROVED<br>Decision: SAFE<br>Fully within Safe-to-Spend and Category Budget"]
```

---

## 3. AI / NLP Components

### 3.1 Intent Recognition & Entity Extraction
The Natural Language Understanding (NLU) pipeline in [`src/ai_coach.py`](src/ai_coach.py) processes raw user inputs:
- **Dollar Amount Extraction**: Uses multi-pattern regex matching (`\$\s*\d+(\.\d{1,2})?`, standalone cost indicators like `50 dollars`, `spend 40`).
- **Category Extraction**: Evaluates keyword memberships across 7 domain categories (`Dining Out`, `Groceries`, `Books & Supplies`, `Transportation`, `Entertainment`, `Shopping`, `Personal Care`).
- **Intent Classifier**: Identifies 5 conversational states:
  - `AFFORDABILITY_CHECK`
  - `BUDGET_QUERY`
  - `BILL_QUERY`
  - `SAVINGS_ADVICE`
  - `GENERAL`

### 3.2 AI Transaction Classifier
Bank merchant descriptions are notoriously cryptic (e.g. `CSULB 49ER BOOKSTORE`, `CHEVRON 0492 GAS`). [`src/classifier.py`](src/classifier.py) implements a multi-tier classification algorithm:

1. **Text Normalization**: Strips store numbers, transaction IDs, special symbols, and applies lowercasing.
2. **Word-Boundary Weighted Keyword Matching**: Evaluates terms with word-boundary guards (`(?<!\w)...(?!\w)`) against a domain dictionary with importance weights ($w_i \in [1.2, 3.0]$), preventing false substring collisions (e.g., `"bar"` inside `"barber"` or `"gas"` inside `"las vegas"`).
3. **Confidence Metric**:
   $$\text{Confidence} = \min\left(0.99, \max\left(0.65, 0.65 + \frac{\text{Score}_{\text{max}}}{5.0} \times 0.34\right)\right)$$
4. **Fallback Handling**: If $\text{Score}_{\text{max}} \le 0$, defaults to `Shopping / Discretionary` with a $0.40$ confidence flag for user audit.

### 3.3 Prompt Engineering & Grounding Context
When dispatching to the external LLM API, the context is formatted with strict system boundaries:

```json
{
  "system_role": "Empathetic, proactive college finance coach.",
  "grounded_state": {
    "checking_balance": 1450.00,
    "upcoming_bills_14d": 720.99,
    "safe_to_spend": 479.01,
    "proposed_purchase": 45.00,
    "category": "Dining Out",
    "verdict": "SAFE",
    "safe_to_spend_after": 434.01,
    "category_remaining_after": 90.15
  },
  "constraints": [
    "NEVER recalculate balances.",
    "State the verdict clearly.",
    "Offer 1 actionable trade-off."
  ]
}
```

---

## 4. Database Schema & Persistence

The system uses an embedded SQLite database (`finance_coach.db`) with zero external DB server requirements:

```mermaid
erDiagram
    ACCOUNTS {
        int id PK
        string user_name
        float checking_balance
        float savings_balance
        float monthly_income
        float emergency_buffer
        timestamp updated_at
    }

    TRANSACTIONS {
        int id PK
        string date
        string description
        float amount
        string category
        int is_recurring
        float confidence
        timestamp created_at
    }

    RECURRING_BILLS {
        int id PK
        string title
        float amount
        int due_day_of_month
        string category
        int is_autopay
        string frequency
    }

    BUDGET_CATEGORIES {
        int id PK
        string category UK
        float monthly_budget
        float current_spent
    }

    CHAT_HISTORY {
        int id PK
        string user_query
        string recognized_intent
        float extracted_amount
        string extracted_category
        string recommendation_status
        string coach_response
        timestamp timestamp
    }
```

---

## 5. Security, Responsible AI & Privacy

1. **Credential Safety**: No API tokens or passwords are committed to the codebase. Credentials are read via environment variables.
2. **Data Minimization**: Operates on synthetic student personas without collecting real PII, bank account numbers, or Social Security Numbers.
3. **Transparent Auditing**: Every chat recommendation is logged in `chat_history` with its underlying mathematical status code.
4. **Clear Educational Scope**: The application explicitly disclaims professional investment, tax, or legal advice, positioning itself strictly as an educational personal finance guide.
