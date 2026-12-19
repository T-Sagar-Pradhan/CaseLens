# CaseLens · payment support routing lab

Open index.html locally. No server, API keys, real customer data or remote calls.
Try “awaiting reimbursement” at 0.25 and 0.45. Watch the model confuse an unfamiliar refund synonym with a transfer, then abstain. Inspect all cases in the results table.

## Reproduce (Python 3.12 and Node 22)
    pip install -r requirements.txt
    python train.py
    cat model.js route.js test.js | node

50 fictional examples → TF-IDF character 3–5 grams → multinomial logistic regression → browser weights → keyword override and abstention. Character features tolerate partial spellings. They also confuse unrelated words sharing fragments. The browser normalizes whitespace before scoring.

## Evaluation
30 separate hand-written examples, six per class. Always guessing one class gets 6/30. Forced predictions get 25/30, macro F1 0.830. At 0.35 the classifier routes 25 with two mistakes. At 0.45 it routes 22 with no observed mistakes, leaving eight for review. Thresholds were inspected on this same split. This is exploratory, not an independent validation of the selected cutoff.

Failure example: “merchant promised credit” maps to Access. English-only keywords can miss scams and mixed intents. Before real use, collect consented labeled data, split by customer and time, tune on validation only, calibrate probabilities and report per-language errors and urgent-case recall on a fresh test set. No automated financial decisions.

AI-assisted educational prototype. No employer affiliation.

## Companion study · LedgerReplay
Run python ledger.py with standard Python. A seeded generator shuffles 1,000 fictional orders with retries, double captures, partial charges and late duplicates. Compare a raw SQL window against the same detector after removing identical event copies. The 120-second rule intentionally misses duplicates 15 minutes apart. Widening the window could flag legitimate recurring payments. The simulator doesn't model those, mutable event IDs or clock skew. The SQL flags candidates for inspection only.

## Stress test · why a good score can be misleading
Run `cat model.js route.js challenge.js audit.js | node > audit.json` to regenerate the baseline case log and compare policies. At 0.45 the original router missed 22 of 24 required escalations, despite making no wrong automatic choices among the 22 routed routine cases. The challenge contains eight account risks, eight mixed requests and eight unsupported questions.

The revised policy (on by default) defers potential risks, conjunctions and unsupported topics before acting on a score. It catches all 24 known cases but routes only 20/30 routine cases. The rules were written after looking at failures. This result checks for regressions only. A conjunction can join a single request and a novel paraphrase can bypass a keyword. Try “a stranger requested a password reset”. Collect fresh blinded examples before drawing conclusions.

### Interview demo
1. Disable extra rules at 0.45. Try “What is your international transfer fee”. The classifier recognizes transfer language even though pricing is out of scope.
2. Enable rules and compare results in both tables. Discuss how much additional human review is acceptable.
3. Explain why the next comparison should use a fresh dataset and a fixed threshold. Include miss rates by safety category and review workload.
