/**
 * AI Finance Coach - Frontend Application Controller
 * Handles live dashboard updates, interactive chat, decision breakdown rendering,
 * and classifier sandbox testing.
 */

document.addEventListener("DOMContentLoaded", () => {
    // Elements
    const safeToSpendVal = document.getElementById("safeToSpendVal");
    const checkingVal = document.getElementById("checkingVal");
    const upcomingBillsVal = document.getElementById("upcomingBillsVal");
    const upcomingBillsCount = document.getElementById("upcomingBillsCount");
    const bufferVal = document.getElementById("bufferVal");
    const budgetMeters = document.getElementById("budgetMeters");
    const billsList = document.getElementById("billsList");
    const txTableBody = document.getElementById("txTableBody");
    const chatStream = document.getElementById("chatStream");
    const chatForm = document.getElementById("chatForm");
    const queryInput = document.getElementById("queryInput");
    const sendBtn = document.getElementById("sendBtn");
    const decisionDrawer = document.getElementById("decisionDrawer");
    const decisionBadge = document.getElementById("decisionBadge");
    const drawerDetails = document.getElementById("drawerDetails");
    const drawerActions = document.getElementById("drawerActions");
    const resetBtn = document.getElementById("resetBtn");
    const engineTag = document.getElementById("engineTag");
    const addTxForm = document.getElementById("addTxForm");
    const txDescInput = document.getElementById("txDescInput");
    const txAmountInput = document.getElementById("txAmountInput");
    const addTxBtn = document.getElementById("addTxBtn");
    const addTxStatus = document.getElementById("addTxStatus");

    // Classifier elements
    const rawTxInput = document.getElementById("rawTxInput");
    const classifyBtn = document.getElementById("classifyBtn");
    const classifierResult = document.getElementById("classifierResult");

    // Format currency helper
    const fmt = (num) => `$${Number(num || 0).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

    // Markdown simple parser for chat responses
    function formatMarkdown(text) {
        if (!text) return "";
        let html = text
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>')
            .replace(/\n\n/g, '</p><p>')
            .replace(/\n• (.*?)(?=\n|$)/g, '<li>$1</li>')
            .replace(/\n- (.*?)(?=\n|$)/g, '<li>$1</li>');
        return `<p>${html}</p>`.replace(/<p><\/p>/g, '');
    }

    // 1. Fetch & Render Dashboard Snapshot
    async function loadSnapshot() {
        try {
            const res = await fetch("/api/snapshot");
            const data = await res.json();

            // Top Cards
            safeToSpendVal.textContent = fmt(data.safe_to_spend);
            checkingVal.textContent = fmt(data.checking_balance);
            upcomingBillsVal.textContent = fmt(data.upcoming_bills_total);
            bufferVal.textContent = fmt(data.emergency_buffer);
            upcomingBillsCount.textContent = `${data.upcoming_bills_14d.length} scheduled obligations`;

            // Budget Meters
            budgetMeters.innerHTML = "";
            data.categories.forEach(cat => {
                let barColor = "#10b981"; // green
                if (cat.percent_used > 85) barColor = "#f43f5e"; // red
                else if (cat.percent_used > 60) barColor = "#f59e0b"; // amber

                const row = document.createElement("div");
                row.className = "budget-meter-row";
                row.innerHTML = `
                    <div class="meter-header">
                        <span><strong>${cat.category}</strong> (${cat.percent_used.toFixed(0)}%)</span>
                        <span style="font-family: var(--font-mono); font-size: 12px;">${fmt(cat.current_spent)} / ${fmt(cat.monthly_budget)}</span>
                    </div>
                    <div class="meter-track">
                        <div class="meter-fill" style="width: ${Math.min(100, cat.percent_used)}%; background-color: ${barColor};"></div>
                    </div>
                `;
                budgetMeters.appendChild(row);
            });

            // Upcoming Bills
            billsList.innerHTML = "";
            if (data.upcoming_bills_14d.length === 0) {
                billsList.innerHTML = "<p class='loading-text'>No upcoming bills in the next 14 days!</p>";
            } else {
                data.upcoming_bills_14d.forEach(bill => {
                    const bRow = document.createElement("div");
                    bRow.className = "bill-row";
                    bRow.innerHTML = `
                        <div class="bill-info">
                            <strong>${bill.title}</strong>
                            <span>Due ${bill.formatted_due} · ${bill.category}</span>
                        </div>
                        <div class="bill-amount">${fmt(bill.amount)}</div>
                    `;
                    billsList.appendChild(bRow);
                });
            }
        } catch (err) {
            console.error("Error loading snapshot:", err);
        }
    }

    // 2. Fetch & Render Transactions Table
    async function loadTransactions() {
        try {
            const res = await fetch("/api/transactions");
            const data = await res.json();
            txTableBody.innerHTML = "";

            data.transactions.forEach(tx => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td style="color: var(--text-muted);">${tx.date}</td>
                    <td><strong>${tx.description}</strong></td>
                    <td><span class="cat-pill">${tx.category}</span></td>
                    <td class="tx-amount">${fmt(tx.amount)}</td>
                `;
                txTableBody.appendChild(tr);
            });
        } catch (err) {
            console.error("Error loading transactions:", err);
        }
    }

    // 3. Append Chat Message to Stream
    function appendMessage(sender, text) {
        const bubble = document.createElement("div");
        bubble.className = `chat-bubble ${sender === "user" ? "user-bubble" : "bot-bubble"}`;

        const avatar = document.createElement("div");
        avatar.className = "bubble-avatar";
        avatar.textContent = sender === "user" ? "👤" : "🤖";

        const content = document.createElement("div");
        content.className = "bubble-content";
        content.innerHTML = formatMarkdown(text);

        bubble.appendChild(avatar);
        bubble.appendChild(content);
        chatStream.appendChild(bubble);
        chatStream.scrollTop = chatStream.scrollHeight;
    }

    // 4. Render Verifiable Decision Drawer
    function renderDecisionDrawer(evalDetails, decision, sourceQuery) {
        if (!evalDetails) {
            decisionDrawer.style.display = "none";
            drawerActions.innerHTML = "";
            return;
        }

        decisionDrawer.style.display = "block";
        decisionBadge.textContent = decision;
        decisionBadge.className = `decision-pill ${decision.replace(" ", "_")}`;

        drawerDetails.innerHTML = `
            <div class="drawer-grid">
                <div class="drawer-item">
                    <div class="drawer-item-title">Purchase Amount</div>
                    <div class="drawer-item-val">${fmt(evalDetails.amount)} (${evalDetails.category})</div>
                </div>
                <div class="drawer-item">
                    <div class="drawer-item-title">Safe-to-Spend (After)</div>
                    <div class="drawer-item-val" style="color: ${evalDetails.safe_to_spend_after >= 0 ? 'var(--accent-emerald)' : 'var(--accent-rose)'};">
                        ${fmt(evalDetails.safe_to_spend_after)}
                    </div>
                </div>
                <div class="drawer-item">
                    <div class="drawer-item-title">Status Code</div>
                    <div class="drawer-item-val">${evalDetails.status_code}</div>
                </div>
                <div class="drawer-item">
                    <div class="drawer-item-title">14-Day Bills Protected</div>
                    <div class="drawer-item-val" style="color: #fca5a5;">${fmt(evalDetails.upcoming_bills_total)}</div>
                </div>
                <div class="drawer-item">
                    <div class="drawer-item-title">Emergency Buffer</div>
                    <div class="drawer-item-val">${fmt(evalDetails.emergency_buffer)}</div>
                </div>
                <div class="drawer-item">
                    <div class="drawer-item-title">${evalDetails.category} Budget Left</div>
                    <div class="drawer-item-val">${fmt(evalDetails.category_remaining_after)}</div>
                </div>
            </div>
        `;

        if (decision === "SAFE" || decision === "CAUTION") {
            drawerActions.innerHTML = `
                <span style="font-size: 12px; color: var(--text-secondary);">Simulate completing this purchase to update live balances:</span>
                <button type="button" id="recordPurchaseBtn" class="btn-record">Record Purchase (${fmt(evalDetails.amount)})</button>
            `;
            const recordBtn = document.getElementById("recordPurchaseBtn");
            recordBtn.addEventListener("click", async () => {
                recordBtn.disabled = true;
                recordBtn.textContent = "Recording...";
                try {
                    const desc = (sourceQuery || `${evalDetails.category} Purchase`).slice(0, 48);
                    const res = await fetch("/api/transactions", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            description: desc,
                            amount: evalDetails.amount,
                            category: evalDetails.category
                        })
                    });
                    if (!res.ok) throw new Error("Failed to record");
                    recordBtn.textContent = "Recorded";
                    appendMessage("bot", `Recorded **${fmt(evalDetails.amount)}** under **${evalDetails.category}**. Checking balance, Safe-to-Spend, and category budgets have been updated.`);
                    await loadSnapshot();
                    await loadTransactions();
                } catch (err) {
                    recordBtn.disabled = false;
                    recordBtn.textContent = `Record Purchase (${fmt(evalDetails.amount)})`;
                }
            });
        } else {
            drawerActions.innerHTML = `
                <span style="font-size: 12px; color: #fda4af;">Purchase blocked from quick-log due to ${evalDetails.status_code}.</span>
            `;
        }
    }

    // 5. Submit Chat Query
    async function submitQuery(queryText) {
        if (!queryText || !queryText.trim()) return;

        appendMessage("user", queryText);
        queryInput.value = "";
        sendBtn.disabled = true;
        sendBtn.textContent = "Analyzing...";

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query: queryText })
            });

            const data = await res.json();
            appendMessage("bot", data.response);

            if (data.engine_source) {
                engineTag.textContent = `AI Engine: ${data.engine_source}`;
            }

            if (data.evaluation_details) {
                renderDecisionDrawer(data.evaluation_details, data.decision, queryText);
            } else {
                decisionDrawer.style.display = "none";
                drawerActions.innerHTML = "";
            }

            // Refresh affected dashboard data after coach logging requests.
            if (data.database_updated) {
                await loadSnapshot();
                await loadTransactions();
            } else {
                loadSnapshot();
            }
        } catch (err) {
            console.error("Chat error:", err);
            appendMessage("bot", "⚠️ Connection error. Please make sure the backend server is running.");
        } finally {
            sendBtn.disabled = false;
            sendBtn.textContent = "Ask Coach";
        }
    }

    chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        submitQuery(queryInput.value);
    });

    // Preset Prompt Chips
    document.querySelectorAll(".chip").forEach(chip => {
        chip.addEventListener("click", () => {
            const prompt = chip.getAttribute("data-prompt");
            queryInput.value = prompt;
            submitQuery(prompt);
        });
    });

    // 6. Test NLP Classifier Sandbox
    async function testClassifier() {
        const text = rawTxInput.value.trim();
        if (!text) return;
        classifyBtn.disabled = true;
        classifyBtn.textContent = "...";

        try {
            const res = await fetch("/api/classify", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ description: text })
            });
            const data = await res.json();

            classifierResult.innerHTML = `
                <div>
                    <div><strong>Predicted Category:</strong> <span class="cat-pill" style="font-size: 13px; font-weight: 600;">${data.category}</span></div>
                    <div style="margin-top: 4px; color: var(--text-secondary);">
                        Confidence: <strong>${(data.confidence * 100).toFixed(0)}%</strong> · <em>${data.explanation}</em>
                    </div>
                </div>
            `;
        } catch (err) {
            classifierResult.textContent = "Classification error";
        } finally {
            classifyBtn.disabled = false;
            classifyBtn.textContent = "Classify";
        }
    }

    classifyBtn.addEventListener("click", testClassifier);
    rawTxInput.addEventListener("keypress", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            testClassifier();
        }
    });

    // 7. Inline Add Transaction Form (Auto-Classified)
    addTxForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const description = txDescInput.value.trim();
        const amount = parseFloat(txAmountInput.value);
        if (!description || isNaN(amount) || amount <= 0) return;

        addTxBtn.disabled = true;
        addTxBtn.textContent = "Logging...";
        addTxStatus.textContent = "";

        try {
            const res = await fetch("/api/transactions", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ description, amount })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || "Failed to log transaction");

            txDescInput.value = "";
            txAmountInput.value = "";
            addTxStatus.textContent = `Logged ${fmt(data.transaction.amount)} as ${data.transaction.category} (${(data.transaction.confidence * 100).toFixed(0)}% confidence).`;
            await loadSnapshot();
            await loadTransactions();
        } catch (err) {
            addTxStatus.textContent = "Could not log transaction.";
        } finally {
            addTxBtn.disabled = false;
            addTxBtn.textContent = "Log Tx";
        }
    });

    // 8. Reset Data Handler
    resetBtn.addEventListener("click", async () => {
        if (!confirm("Reset database to baseline student data?")) return;
        try {
            await fetch("/api/reset", { method: "POST" });
            chatStream.innerHTML = `
                <div class="chat-bubble bot-bubble">
                    <div class="bubble-avatar">🤖</div>
                    <div class="bubble-content">
                        <p><strong>Database reset successfully!</strong> Baseline student transactions and balances restored.</p>
                    </div>
                </div>
            `;
            decisionDrawer.style.display = "none";
            loadSnapshot();
            loadTransactions();
        } catch (err) {
            alert("Error resetting database.");
        }
    });

    // Initial Load
    loadSnapshot();
    loadTransactions();
    testClassifier();
});
