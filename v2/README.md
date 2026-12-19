# CaseLens — Financial intelligence lab

[Live interface](https://t-sagar-pradhan.github.io/CaseLens/v2/public/) • [Original five-intent experiment](https://t-sagar-pradhan.github.io/CaseLens/legacy.html)

CaseLens combines an inspectable BANKING77 intent classifier, confidence-based routing, and an event-replay investigation lab. This is an AI-assisted educational project, independent of any bank, and does not move money or make financial/account decisions.

## Run
```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --port 8000
python -m unittest test_v2 -v
```
The static interface performs the same model inference in-browser without credentials. The FastAPI service provides POST /api/classify, GET /api/metrics and GET /api/health, plus frontend serving. Public hosting is static; the API is locally runnable or Docker-deployable.
## Benchmark
BANKING77 (PolyAI, CC BY 4.0), Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders" (2020). [Data card](https://huggingface.co/datasets/PolyAI/banking77), [source data](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data). No training messages are bundled. Features are word, bigram and character TF-IDF; linear SVM scores are temperature-scaled on a stratified validation split; int8 weight compression is evaluated after quantization. 
- 8,402 training / 1,601 validation / 3,080 official test / 77 labels.
- Test top-1 accuracy 90.88%, macro F1 0.9089.
- The smallest threshold achieving 95% accepted precision on validation was 0.65. On official test, 2,749 accepted, 121 incorrect (95.60% accepted precision). These metrics omit the separate hand-written account-risk rules and concern in-domain English utterances only.
- The selected threshold is not a guarantee. The classifier can misroute out-of-domain or high-risk requests. Test-set examples used for runtime implementation parity are not used for fit, threshold selection or additional independent evaluation.
- No PII storage. Journal stores local label, confidence, time and feedback, never source text.

Rebuild with `pip install -r requirements-train.txt && python train.py`. The source CSV hash and confusion metrics are in public/model-meta.json. Split gzip artifact supports the same int8 model in Python and modern browsers.

## Ledger replay
A deterministic seed generates 1,000 fictional orders with normal events, event retries, double and delayed captures and partial charges. The UI compares event-ID deduplication and time windows with known simulation ground truth. It is an isolated simulation, and cannot establish accuracy on genuine payment data. The original SQL experiment remains in the repository.

## Architecture
```mermaid
flowchart LR
    A[Message] --> B[TF-IDF]
    B --> C[Linear SVM]
    C --> D[Calibrated scores]
    D --> E[Route or review]
```
Interview: reproduce the benchmark; compare coverage against accepted accuracy, explain why calibration on a different distribution may fail, and contrast event deduplication with business-level duplicate detection.
