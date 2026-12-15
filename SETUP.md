# AI Finance Coach - Setup, Configuration & Reproduction Guide

> **CECS 451 Term Project · Phase 2 Technical Documentation**  
> **Author**: Reuben Cherian (Documentation Lead) on behalf of Team 4

---

## 1. System Requirements

- **Operating System**: macOS (Intel or Apple Silicon), Linux (Ubuntu, Debian, Fedora), or Windows 10/11.
- **Python**: Version 3.8 or higher (`python3 --version`).
- **Dependencies**: **0 external packages required!** The entire prototype runs on the standard library.
- **Network**: Internet connection is only required if you choose to connect an optional external OpenAI API key. The local grounded reasoning engine runs 100% offline.

---

## 2. Installation Steps

### Step 1: Clone or Unpack the Repository
```bash
git clone https://github.com/Team4-CECS451/ai-finance-coach.git
cd ai-finance-coach
```

### Step 2: Verify Python Environment
Check that Python 3 is installed:
```bash
python3 --version
# Output should be Python 3.8.x or newer
```

*(On Windows, you may use `python` instead of `python3`).*

---

## 3. Configuration & Credential Management

The prototype uses **safe environment variables** for credential management in compliance with Phase 2 grading criteria.

### Default Mode: Zero-Config Local AI Engine (Recommended for Grading)
You do **not** need to set any API keys. The system automatically initializes with its built-in deterministic grounding engine and pre-seeded student dataset.

### (Optional) External OpenAI LLM Mode
If you wish to test with OpenAI's API:

1. Copy the example configuration file:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` in any text editor and supply your key:
   ```bash
   OPENAI_API_KEY="sk-..."
   OPENAI_MODEL="gpt-4o-mini"
   ```
3. Alternatively, export it directly in your terminal session:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

*Security Note: `.env` is listed in `.gitignore` and will never be committed to version control.*

---

## 4. Running the Prototype

### Option A: Modern Web Dashboard (Full Interactive Experience)
To launch the interactive web application:
```bash
python3 app.py
```
*Console output:*
```text
=================================================================
 AI FINANCE COACH WEB APP (CECS 451 PHASE 2 PROTOTYPE)
 Server running at: http://localhost:8000
 Press Ctrl+C to stop the server
=================================================================
```
Open your browser to:
```text
http://localhost:8000
```

#### What You Can Do in the Web Dashboard:
1. **View Live Balances**: Inspect Liquid Checking, Upcoming 14-Day Bills, Discretionary Safe-to-Spend, and Protected Safety Buffer.
2. **Interactive Spending Coach**: Click any of the **Quick Prompt Chips** or enter your own question (e.g., *"Can I spend $30 on sushi tonight?"*).
3. **Inspect Verifiable Decision Math & Record Purchases**: Notice the drawer that opens beneath the chat showing the exact calculations, status code, and category budget changes. For `SAFE` or `CAUTION` items, click **Record Purchase** to simulate completing the purchase and watch balances and category meters update live.
4. **Test the NLP Classifier Sandbox & Live Ledger**: Enter any merchant name (e.g., `TRADER JOES #102` or `CHEVRON GAS`) in the classifier sandbox, or log a custom transaction directly in the **Ingested Student Transactions** panel.
5. **Reset Data**: Click "Reset Demo Data" in the navigation bar to reset the database back to initial state.

---

### Option B: Command Line Interface (CLI Mode)

#### 1. Interactive Terminal Conversation
```bash
python3 cli.py --interactive
```
*Allows entering queries and conversing with the coach directly in your shell.*

#### 2. One-Off Spending Inquiries
```bash
python3 cli.py --query "Can I afford to spend $45 on dinner at Chipotle tonight?"
```

#### 3. View Full Financial Health & Bills Summary
```bash
python3 cli.py --summary
```

#### 4. Test the NLP Transaction Classifier
```bash
python3 cli.py --classify "CSULB 49ER BOOKSTORE TEXTBOOKS"
```

#### 5. Reset Database
```bash
python3 cli.py --reset
```

---

## 5. Reproducing Sample Test Results

Graders can verify the prototype in seconds using the automated test suite.

### 1. Automated 5-Scenario Verification Suite
```bash
python3 cli.py --test
```
This tests the five core scenarios:
1. **TC-1**: Affordable spending inquiry ($\$25$ Chipotle) $\to$ `SAFE`
2. **TC-2**: Category over-budget inquiry ($\$70$ Concert) $\to$ `CAUTION`
3. **TC-3**: High-risk purchase threatening rent/bills ($\$850$ Laptop) $\to$ `NOT RECOMMENDED`
4. **TC-4**: Direct account overdraft inquiry ($\$2000$ Car) $\to$ `NOT RECOMMENDED`
5. **TC-5**: Information inquiry on scheduled bills $\to$ `BILL_QUERY`
6. **Classifier**: Multi-token bookstore description $\to$ `Books & Supplies`

### 2. Comprehensive Unit Test Suite
```bash
python3 -m unittest tests/test_core.py
```

### 3. Phase 3 Quantitative Evaluation & Baseline Comparison
```bash
python3 cli.py --eval
```
This runs the benchmark suite (`eval/evaluate.py`) across 60 labeled transactions, 30 NLU queries, and 30 simulated financial scenarios, outputting accuracy/precision/recall/F1 metrics, baseline comparisons, and failure analyses, and saving results to `eval/evaluation_results.json`.

---

## 6. Troubleshooting

- **Port 8000 is already in use:**
  Run the server on an alternative port:
  ```bash
  python3 app.py 8080
  ```
- **Command `python3` not found on Windows:**
  Use `python` instead:
  ```cmd
  python app.py
  ```
- **Database lock or corruption:**
  Simply run `python3 cli.py --reset` or delete `finance_coach.db` (it will auto-regenerate on next start).
