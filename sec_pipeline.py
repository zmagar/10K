import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_NAME = 'all-MiniLM-L6-v2'
CHUNK_SIZE = 254
OVERLAP = 32
SCHEMA_VERSION = 1
SECTIONS = ('item_1', 'item_1A', 'item_7')
BSON_LIMIT = 16 * 1024 * 1024


def load_config():
    with open(os.path.join('edgar-crawler', 'config.json'), 'r') as f:
        return json.load(f)


def download_filings():
    logger.info("Starting to download filings...")
    current_dir = os.getcwd()
    edgar_crawler_dir = os.path.join(current_dir, 'edgar-crawler')
    os.chdir(edgar_crawler_dir)
    try:
        subprocess.run([sys.executable, 'edgar_crawler.py'], check=True)
        subprocess.run([sys.executable, 'extract_items.py'], check=True)
        logger.info("Finished downloading and extracting filings.")
    except Exception as e:
        logger.error(f"Error in downloading process: {str(e)}")
    finally:
        os.chdir(current_dir)


def extract_xbrl_data(xbrl_data):
    concepts = {
        'revenue': ['us-gaap:Revenues', 'us-gaap:SalesRevenueNet'],
        'net_income': ['us-gaap:NetIncomeLoss', 'us-gaap:ProfitLoss'],
        'total_assets': ['us-gaap:Assets'],
        'total_liabilities': ['us-gaap:Liabilities'],
        'operating_cash_flow': ['us-gaap:NetCashProvidedByUsedInOperatingActivities']
    }

    extracted = {}
    for key, tags in concepts.items():
        for tag in tags:
            facts = xbrl_data.instance.query_facts(concept=tag)
            if not facts.empty:
                extracted[key] = str(facts.sort_values('end_date', ascending=False).iloc[0]['value'])
                break
    return extracted


def read_sections(cik, filing_date):
    folder = Path('edgar-crawler/datasets/EXTRACTED_FILINGS')
    files = folder.glob(f"{int(cik)}_10K_*.json")
    for path in sorted(files, key=lambda p: p.name.split('_')[2], reverse=True):
        file_date = datetime.strptime(path.name.split('_')[2], '%Y')
        if file_date.year <= filing_date.year:
            with path.open(encoding='utf-8') as f:
                data = json.load(f)
            return {section: data.get(section) or '' for section in SECTIONS}
    return {}


def chunk_text(text, tokenizer, size, overlap):
    """Yield original substrings, including whitespace between consecutive tokens."""
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than the chunk size")
    if not text.strip():
        return

    offsets = tokenizer(text, add_special_tokens=False, truncation=False,
                        return_offsets_mapping=True, verbose=False)['offset_mapping']

    def boundary(index):
        if index == 0:
            return 0
        if index == len(offsets):
            return len(text)
        return offsets[index][0]

    def word_start(index, minimum):
        # Prefer a nearby whitespace break without sacrificing a long word.
        for candidate in range(index, max(minimum - 1, index - 9), -1):
            if text[boundary(candidate) - 1].isspace():
                return candidate
        return index

    start = 0
    while start < len(offsets):
        end = min(start + size, len(offsets))
        if end < len(offsets):
            end = word_start(end, start + overlap + 1)
        # A WordPiece continuation can tokenize differently on its own.
        while end > start:
            chunk = text[boundary(start):boundary(end)]
            ids = tokenizer(chunk, add_special_tokens=False, truncation=False)['input_ids']
            if 0 < len(ids) <= size:
                break
            end -= 1
        else:
            raise ValueError("Cannot fit a token into the model's input limit")
        yield chunk
        if end == len(offsets):
            return
        # Base the next window on the actual cut, including any shortening.
        next_start = max(start + 1, end - overlap)
        start = word_start(next_start, start + 1) if overlap else next_start


def ensure_indexes(db):
    db['filings'].create_index([('cik', 1), ('accession', 1)], unique=True)
    db['filings'].create_index([('ticker', 1), ('filing_date', -1)])
    db['chunks'].create_index([
        ('cik', 1), ('accession', 1), ('section', 1), ('chunk_index', 1)
    ], unique=True)


def checked_upsert(collection, key, document):
    from bson import BSON, ObjectId

    # Account for the ObjectId MongoDB assigns on insert.
    if len(BSON.encode({'_id': ObjectId(), **document})) >= BSON_LIMIT:
        raise ValueError(f"Document for {key} reaches the MongoDB BSON size limit")
    collection.replace_one(key, document, upsert=True)


def store_chunks(collection, key, sections, model, settings):
    counts = {}
    for section in SECTIONS:
        section_key = {**key, 'section': section}
        chunks = list(chunk_text(sections.get(section, ''), model.tokenizer,
                                 settings['chunk_size'], settings['overlap']))
        count = len(chunks)
        if count:
            vectors = model.encode(chunks)
            for index, (text, vector) in enumerate(zip(chunks, vectors, strict=True)):
                chunk_key = {**section_key, 'chunk_index': index}
                checked_upsert(collection, chunk_key, {
                    **chunk_key, 'text': text, 'vector': vector.tolist()
                })
        collection.delete_many({**section_key, 'chunk_index': {'$gte': count}})
        if collection.count_documents(section_key) != count:
            raise RuntimeError(f"Unexpected chunk count for {section_key}")
        counts[section] = count
    return counts


def process_filing(db, ticker, company, filing, model, settings):
    cik = str(company.cik).zfill(10)
    if len(cik) != 10 or not cik.isascii() or not cik.isdigit() or not filing.accession_no:
        raise ValueError("A valid CIK and accession number are required for chunk storage")
    key = {'cik': cik, 'accession': filing.accession_no}
    filings = db['filings']
    if filings.find_one({**key, **settings, 'status': 'complete'}):
        return

    xbrl_data = filing.xbrl()
    if not xbrl_data:
        logger.warning(f"No XBRL data available for {company.name} filing from {filing.filing_date}")
        return

    document = {
        **key, **settings, 'ticker': ticker, 'company_name': company.name,
        'filing_date': filing.filing_date.isoformat(),
        'financial_data': extract_xbrl_data(xbrl_data),
        'status': 'processing',
    }
    checked_upsert(filings, key, document)
    sections = read_sections(key['cik'], filing.filing_date)
    counts = store_chunks(db['chunks'], key, sections, model, settings)
    document['chunk_counts'] = counts
    if any(counts.values()):
        document['status'] = 'complete'
    else:
        document['status'] = 'missing_text'
        logger.warning("No usable extracted text for %s", key)
    checked_upsert(filings, key, document)


def process_company_filings(ticker, crawler_config, db, model):
    from edgar import Company

    logger.info(f"Processing filings for {ticker}")
    company = Company(ticker)
    special_tokens = model.tokenizer.num_special_tokens_to_add(pair=False)
    settings = {
        'model_name': MODEL_NAME,
        'chunk_size': min(CHUNK_SIZE, model.max_seq_length - special_tokens),
        'overlap': OVERLAP,
        'schema_version': SCHEMA_VERSION,
    }
    for filing in company.get_filings(form='10-K', is_xbrl=True):
        if crawler_config['start_year'] <= filing.filing_date.year <= crawler_config['end_year']:
            process_filing(db, ticker, company, filing, model, settings)


def main():
    from edgar import set_identity
    from pymongo import MongoClient
    from sentence_transformers import SentenceTransformer

    config = load_config()
    logging.basicConfig(level=logging.INFO)
    crawler_config = config['edgar_crawler']
    set_identity(crawler_config['user_agent'])

    mongodb = config.get('mongodb', {})
    client = MongoClient(mongodb.get('uri', 'mongodb://localhost:27017/'))
    try:
        db = client[mongodb.get('database', 'sec_filings_db')]
        ensure_indexes(db)
        model = SentenceTransformer(MODEL_NAME)

        download_filings()
        for ticker in crawler_config['cik_tickers']:
            try:
                process_company_filings(ticker, crawler_config, db, model)
            except Exception as e:
                logger.error(f"Error processing {ticker}: {str(e)}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
