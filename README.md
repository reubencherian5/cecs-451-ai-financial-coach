# AI Finance Coach (CECS 451 Phase 3 Prototype)

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/prototype-Phase%203%20MVP-success.svg)]()
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(Standard%20Library)-brightgreen.svg)]()

> **CECS 451: Artificial Intelligence – Fall 2026**  
> **Team 4**: Krysler Bagunu, John Bavouset, Reuben Cherian, Frederik Maximilian Wussow  
> **Phase 3 Deliverable**: Evaluated MVP Prototype, Technical Documentation, and Final Report  
> **Repository**: [https://github.com/Team4-CECS451/ai-finance-coach](https://github.com/Team4-CECS451/ai-finance-coach) *(placeholder)*

---

## 1. Executive Summary and Project Objective

Existing budgeting applications (e.g., Mint, Rocket Money, YNAB) focus heavily on retrospective reports—showing users where their money went after it was already spent. For young adults and college students (ages 18–30), this retrospective approach fails to prevent costly mistakes like overdraft fees, unpaid bills, and high-interest credit card debt.

**AI Finance Coach** is a proactive, conversational AI financial assistant that evaluates everyday spending decisions **before the user completes a purchase**. By coupling a **deterministic financial rules engine** (which calculates liquid cash, upcoming 14-day obligations, emergency reserves, and category budgets) with an **AI intent and reasoning coach**, the system answers natural language inquiries (e.g., *"Can I afford a $45 dinner tonight?"*) with grounded, verified, and student-empathetic advice.

---

## 2. Key Prototype Features (Phase 2 Completed)

1. **Deterministic Cash-Flow and Safe-to-Spend Engine**:
   - Calculates true discretionary cash using the formula:
     $$\text{Safe-to-Spend} = \max\left(0, \text{Checking Balance} - \text{Upcoming Bills}_{\text{14-Day}} - \text{Emergency Buffer}\right)$$
   - Prevents AI hallucinations by locking arithmetic in Python code rather than allowing the LLM to estimate numbers.

2. **Dual-Tier Conversational AI Coach**:
   - **Intent and Entity Extraction**: Parses amounts ($\$XX.XX$), categories, and conversational goals from natural language queries.
   - **External LLM Integration**: Connects to OpenAI-compatible APIs (`gpt-4o-mini`) using safe environment variables.
   - **Deterministic Fallback Synthesizer**: Runs 100% offline out-of-the-box if no API key is provided, ensuring graders can inspect and run the entire AI workflow without external credentials.

3. **Multi-Tier NLP Transaction Classifier**:
   - Classifies raw bank merchant descriptions (e.g., `CSULB 49ER BOOKSTORE TEXTBOOKS`, `CHEVRON 0492 GAS`) into student budget categories.
   - Outputs category predictions with calibrated confidence scores ($0.65$ to $0.99$) and matched keyword rationales.

4. **Dual User Interfaces and Live Transaction Logging**:
   - **Interactive Web Dashboard**: Serves a single-page responsive UI on `http://localhost:8000` with live metrics, visual category meters, upcoming bills table, live transaction logging (`POST /api/transactions` with auto-categorization and real-time balance/budget updates), and interactive chat that can log deposits and add monthly recurring bills.
   - **Terminal CLI, Verification, and Evaluation Suite**: Allows instant evaluation, interactive terminal conversations, single-command test reproduction, and quantitative baseline benchmarking (`python3 cli.py --eval`) with zero dependencies.

---

## 3. System Architecture and Workflow

The architecture follows a **Deterministic Grounded RAG (Retrieval-Augmented Generation)** pattern:

```mermaid
flowchart TD
    subgraph Data_Layer ["Data Layer (SQLite & Ingestion)"]
        A[Synthetic Student Profile & Balances]
        B[Transaction History Log]
        C[14-Day Recurring Bills Schedule]
    end

    subgraph User_Interface ["User Interfaces"]
        UI_Web["Web Dashboard (http://localhost:8000)"]
        UI_CLI["CLI & Automated Test Runner (cli.py)"]
    end

    subgraph Core_Engine ["Deterministic Processing Engine"]
        FE[Financial Rules & Safe-to-Spend Engine]
        TC[AI / NLP Transaction Classifier]
    end

    subgraph AI_Layer ["AI & Reasoning Layer"]
        NLU[Intent & Entity Extraction]
        Grounding[Grounded Prompt Synthesizer]
        LLM[External LLM / Local AI Reasoning Engine]
    end

    User_Interface -->|User Spending Query| NLU
    NLU -->|Extracted Amount & Category| FE
    Data_Layer -->|Balances & Scheduled Bills| FE
    FE -->|Verifiable Math & Decision Tiers| Grounding
    Grounding --> LLM
    LLM -->|Empathetic Actionable Advice| User_Interface
    Data_Layer -->|Raw Merchant Logs| TC
    TC -->|Categorized Tx with Confidence| User_Interface
```

For full architectural blueprints, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 4. Quick Start and Setup Guide

### 1. Prerequisites
- **Python 3.8+** (Tested on Python 3.8, 3.10, 3.11, 3.12, 3.13 on macOS, Linux, and Windows).
- **Zero External Dependencies Required**: The prototype runs entirely on Python's built-in standard library (`http.server`, `sqlite3`, `json`, `urllib.request`, `re`, `unittest`).

### 2. Clone the Repository
```bash
git clone https://github.com/Team4-CECS451/ai-finance-coach.git
cd ai-finance-coach
```

### 3. Run the Automated Test Suite (Instant Verification)
Run the 5-point test suite to verify all Phase 2 requirements in under 1 second:
```bash
python3 cli.py --test
```
*Expected Result:*
```text
=======================================================
   RUNNING CECS 451 PHASE 2 AUTOMATED TEST SUITE
=======================================================
Running TC-1 (Safe Affordable Purchase)... -> [PASS]
Running TC-2 (Budget Caution - Exceeds Category Limit)... -> [PASS]
Running TC-3 (High Risk - Threatens Rent/Bills)... -> [PASS]
Running TC-4 (Direct Overdraft Check)... -> [PASS]
Running TC-5 (Information Query - Upcoming Bills)... -> [PASS]
Testing NLP Transaction Classifier... -> [PASS]
>>> ALL PHASE 2 VERIFICATION TESTS PASSED SUCCESSFULLY! <<<
```

### 4. Launch the Interactive Web Dashboard
```bash
python3 app.py
```
Open your browser and navigate to:
```text
http://localhost:8000
```
- Click any of the **Quick Prompt Chips** to see live decision explanations.
- Test custom spending questions in the chat bar.
- Test raw merchant descriptions in the **AI Transaction Classifier Sandbox**.
- Click **Reset Demo Data** at any time to return to the baseline state.

### 5. Run the Quantitative Evaluation & Baseline Comparison (Phase 3)
Run the evaluation benchmark across 60 labeled transactions, 30 NLU queries, and 30 financial decision scenarios:
```bash
python3 cli.py --eval
```
This compares the prototype against majority-class, raw-substring, and naive checking-balance baselines, prints failure analyses, and writes `eval/evaluation_results.json`.

### 6. Run the Interactive CLI (Terminal Mode)
```bash
# Interactive chat in terminal:
python3 cli.py --interactive

# Query a single spending question directly:
python3 cli.py --query "Can I afford to spend $40 on dinner tonight?"

# Inspect current financial balances & upcoming bills:
python3 cli.py --summary

# Test the NLP classifier on custom text:
python3 cli.py --classify "CSULB 49ER BOOKSTORE"
```

For detailed platform-specific installation and credential management, see [SETUP.md](SETUP.md).

---

## 5. Codebase Structure and File Explanations

| File / Directory | Description and Technical Function |
| :--- | :--- |
| [`app.py`](app.py) | Lightweight HTTP/REST server using `http.server.ThreadingHTTPServer`. Serves static UI and provides endpoints (`/api/snapshot`, `/api/transactions` [GET/POST], `/api/chat`, `/api/classify`, `/api/reset`). |
| [`cli.py`](cli.py) | Terminal interface, sample reproducer, automated test runner (`--test`), and Phase 3 evaluator (`--eval`). |
| [`eval/evaluate.py`](eval/evaluate.py) | Quantitative benchmark suite comparing the NLP classifier, NLU parser, and financial decision engine against baselines with failure analysis. |
| [`src/ai_coach.py`](src/ai_coach.py) | Conversational AI orchestrator. Handles NLP intent extraction, entity parsing, prompt synthesis, OpenAI API integration, and local reasoning fallback. |
| [`src/financial_engine.py`](src/financial_engine.py) | Deterministic math engine. Calculates 14-day bill projections, Safe-to-Spend limits, and multi-tier purchase evaluation (`SAFE`, `CAUTION`, `NOT RECOMMENDED`). |
| [`src/classifier.py`](src/classifier.py) | AI / NLP Transaction Classifier combining regex pattern matching and token similarity scoring to categorize bank transactions. |
| [`src/database.py`](src/database.py) | SQLite schema, connection pooling, and CRUD operations for accounts, transactions, recurring bills, category budgets, and chat history. |
| [`src/seed_data.py`](src/seed_data.py) | Realistic baseline generator for college student finances (Alex, CSULB student profile with rent, utilities, textbooks, groceries). |
| [`static/index.html`](static/index.html) | Responsive dashboard layout with metric cards, budget meters, upcoming bills, classifier sandbox, and chat interface. |
| [`static/style.css`](static/style.css) | Custom FinTech UI styles, CSS variables, dark-mode styling, responsive grid, and decision pills. |
| [`static/app.js`](static/app.js) | Frontend controller: AJAX polling, Markdown parsing, real-time DOM updates, and decision drawer rendering. |
| [`tests/test_core.py`](tests/test_core.py) | Automated unit and integration test suite (`unittest`). |
| [`.env.example`](.env.example) | Safe environment configuration template for API credentials. |

---

## 6. Completed Work vs. Planned Work (Phase 3 Checklist)

| Area | Completed in Phase 2 & 3 (MVP & Evaluation) | Future Roadmap (Post-Course) |
| :--- | :--- | :--- |
| **Financial Calculations** | [Completed] Deterministic Safe-to-Spend formula<br>[Completed] Exact calendar-month 14-day bill projection window<br>[Completed] Emergency buffer reserve protection | [Planned] Multi-month predictive forecasting model<br>[Planned] Dynamic emergency fund goal scaling |
| **AI / NLP Capabilities** | [Completed] Intent recognition (Affordability, Bills, Budget, Advice)<br>[Completed] Entity extraction for dollar amounts and categories<br>[Completed] Deterministic grounding pipeline (hallucination-free)<br>[Completed] Word-boundary NLP transaction classifier with confidence scoring<br>[Completed] Quantitative benchmark suite and baseline comparisons (`--eval`) | [Planned] Multi-turn dialogue context memory<br>[Planned] Multi-unit quantity math in NLU (`2 tickets at $18 each`)<br>[Planned] ML/embedding-based out-of-vocabulary merchant generalization |
| **Data & Storage** | [Completed] SQLite relational database schema<br>[Completed] Realistic student transaction seed dataset<br>[Completed] Live transaction recording with balance/budget updates<br>[Completed] Chat interaction audit log | [Planned] Plaid / sandbox bank OAuth integration<br>[Planned] Multi-user profile management |
| **User Experience** | [Completed] Real-time responsive web dashboard<br>[Completed] Interactive terminal CLI mode<br>[Completed] Visual decision breakdown drawer with 1-click purchase recording | [Planned] Mobile-optimized PWA layout<br>[Planned] Proactive browser push notifications |

---

## 7. Phase 3 Performance Evaluation Summary

Running `python3 cli.py --eval` benchmarks the prototype across 60 labeled transactions, 30 NLU queries, and 30 simulated financial scenarios. In the recorded Phase 3 baseline run:

| Benchmark Component | Metric | Baseline | AI Finance Coach |
| :--- | :--- | :--- | :--- |
| **NLP Transaction Classifier** (`N = 60`, 9 classes) | Accuracy / Macro-F1 | Majority: `13.3%` / `2.6%`<br>Raw Substring: `95.0%` / `95.0%` | **`96.7%` / `96.5%`** |
| **NLU Intent & Entity Parser** (`N = 30` queries) | Intent / Amount / Category | — | **`100.0%` / `93.3%` / `93.3%`** |
| **Financial Decision Engine** (`N = 30` scenarios) | Decision Accuracy | Naive Balance: `36.7%` | **`100.0%`** |
| **Risk Prevention** (`21` risky scenarios) | False Approvals Prevented | Naive approved `19 / 21` | **`100.0%`** prevented (`0` missed) |

**Failure Analysis & Known Limitations**:
- **Transaction Classifier (`2 / 60` missed)**: Out-of-vocabulary P2P descriptors (`VENMO PAYMENT ROOMMATE`) and multi-department merchants (`APPLE.COM/BILL ICLOUD`) remain ambiguous without item-level or recipient metadata.
- **NLU Entity Extraction (`2 / 30` queries)**: Multi-unit quantity arithmetic (`Can I afford 2 movie tickets at $18 each?` extracts `$18.00` instead of `$36.00`) and uncommon big-ticket nouns (`used car`) are documented for future expansion.
- All **8 unit tests** in [`tests/test_core.py`](tests/test_core.py) and all **5 CLI verification cases** (`cli.py --test`) pass.

---

## 8. Security and Privacy Practices

In accordance with Phase 2 and Phase 3 requirements:
- **No Hardcoded Secrets**: All external API keys are read via `os.environ.get("OPENAI_API_KEY")`. A safe [`.env.example`](.env.example) is provided.
- **Data Minimization and PII Stripping**: The system operates entirely on synthetic data. In production, personal account numbers and names are stripped before prompt formulation.
- **Hallucination Prevention**: Financial balances and eligibility criteria are computed strictly by deterministic Python algorithms; the AI model only interprets and explains the results.

---

## 9. Team Responsibilities and Contributions

- **Reuben Cherian**: Repository technical documentation ([`README.md`](README.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`SETUP.md`](SETUP.md)), code explanation, and GitHub repository configuration.
- **Krysler Bagunu**: Prototype progress and final report synthesis, market requirement alignment, and Canvas deliverable submissions.
- **John Bavouset**: Deterministic financial engine implementation, 14-day cash-flow forecasting logic, and test/evaluation scenarios.
- **Frederik Maximilian Wussow**: Conversational AI pipeline, intent extraction, NLP transaction classifier, and frontend dashboard integration.

---

## 10. AI Disclosure

AI coding assistants were used during development to support the team with:
- **Debugging**: Diagnosing and resolving edge cases across the NLU intent parser, transaction classifier text normalization, and calendar rollover logic.
- **Prototype UI Creation**: Assisting with the HTML, CSS, and JavaScript implementation of the interactive web dashboard (`static/index.html`, `static/style.css`, `static/app.js`).
- **Test Case Authoring**: Drafting unit tests, regression assertions, and labeled evaluation scenarios in `tests/test_core.py` and `eval/evaluate.py`.
- **Documentation**: Assisting in writing and structuring the repository `README.md`.

All generated code, architectural decisions, evaluation outputs, and documentation were reviewed, verified, and executed by the team.
