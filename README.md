# SEC 10-K pipeline

This Python script downloads SEC annual reports, reads five financial figures from XBRL and stores the figures, filing text and embeddings in MongoDB. The project began as volunteer work for an AI startup and was later reworked.

## Problems found and fixed

- The model cut off long sections at 256 tokens. The pipeline now splits them into overlapping chunks that fit the limit.
- Matching by year could store text from the wrong filing. Matching by CIK and exact accession number fixed this and exposed an outdated SEC index file.

## Setup

Use Python 3.11 and a running MongoDB server. Run these commands from the project root on a fresh checkout. Clone [edgar-crawler](https://github.com/nlpaueb/edgar-crawler) separately at the revision used here.

```bash
git clone https://github.com/nlpaueb/edgar-crawler.git
git -C edgar-crawler checkout 1731e95fdde5f591634a46ce7477d23e60e68642
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp config.example.json edgar-crawler/config.json
```

The copy replaces the crawler's sample config. If you already have a personal config, edit it in place. Keep it private.

In `edgar-crawler/config.json`, replace the sample name and email in `user_agent`, choose tickers and filing years, and set the MongoDB URI and database. The example uses a local database called `sec_filings_example`. Keep `EXTRACTED_FILINGS` as the output folder. Leave `skip_present_indices` false to refresh quarterly indices that could otherwise miss new filings.

## Run

```bash
.venv/bin/python sec_pipeline.py
```

The first run may download the embedding model. The final summary counts completed, skipped, incomplete and failed filings. A failed script stops processing. Individual filing failures and missing text cause a non-zero exit. Finding no new downloads is normal.

## How it works

- edgar-crawler extracts business, risk factors and management discussion (Items 1, 1A and 7). The pipeline matches text by company ID (CIK) and exact SEC accession number.
- edgartools reads company-wide revenue, net income and operating cash flow for the full fiscal year, plus assets and liabilities at year-end.
- `all-MiniLM-L6-v2` embeds up to 254 content tokens per chunk, leaving room for two special tokens. Chunks target 32 tokens of overlap and prefer word boundaries.
- Separate chunk documents keep years of vectors out of a single company document. Unique indexes prevent duplicate filings and chunks.
- A rerun retries interrupted filings and missing text. It skips completed filings unless the model name, chunk size, overlap or schema version changed.

## Example documents

**filings** — Apple’s 2024 10-K, with the MongoDB ID omitted.

```json
{
  "ticker": "AAPL", "company_name": "Apple Inc.",
  "cik": "0000320193", "accession": "0000320193-24-000123",
  "filing_date": "2024-11-01", "status": "complete",
  "financial_data": {
    "revenue": {"value": 391035000000, "tag": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "end_date": "2024-09-28"},
    "net_income": {"value": 93736000000, "tag": "us-gaap:NetIncomeLoss", "end_date": "2024-09-28"},
    "total_assets": {"value": 364980000000, "tag": "us-gaap:Assets", "end_date": "2024-09-28"},
    "total_liabilities": {"value": 308030000000, "tag": "us-gaap:Liabilities", "end_date": "2024-09-28"},
    "operating_cash_flow": {"value": 118254000000, "tag": "us-gaap:NetCashProvidedByUsedInOperatingActivities", "end_date": "2024-09-28"}
  },
  "chunk_counts": {"item_1": 13, "item_1A": 56, "item_7": 14},
  "model_name": "all-MiniLM-L6-v2", "chunk_size": 254,
  "overlap": 32, "schema_version": 3
}
```

**chunks** — This example uses a fictional company, made-up text and a shortened sample vector.

```json
{
  "cik": "9999999999", "accession": "9999999999-24-000001",
  "section": "item_7", "chunk_index": 0,
  "text": "Operating expenses include salaries and rent.",
  "vector": [0.0214, -0.0381, 0.0162]
}
```

## Offline tests

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The pipeline tests use local fixtures and mocks. They need no SEC connection, running MongoDB server or model download.

The pipeline was also run on 2024 filings from Apple, Microsoft, Costco, JPMorgan and Progressive.

## Limitations

- Some companies use `item_7` only to point to another document. A single chunk triggers a warning and leaves the filing status unchanged.
- Missing or ambiguous figures are stored as `null`. The pipeline does not estimate them.
- Partial failure detection relies on crawler messages and, when needed, index and metadata files. Changes upstream can affect detection.
- The pipeline stores vectors but has no search function yet.

## Credits

The NLP Group at AUEB provides [edgar-crawler](https://github.com/nlpaueb/edgar-crawler) under the [GNU General Public License v3](https://github.com/nlpaueb/edgar-crawler/blob/1731e95fdde5f591634a46ce7477d23e60e68642/LICENSE).

Pipeline improvements were made with an AI coding agent and human review.
