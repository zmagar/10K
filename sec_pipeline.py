import csv
import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, DecimalException
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_NAME = 'all-MiniLM-L6-v2'
CHUNK_SIZE = 254
OVERLAP = 32
SCHEMA_VERSION = 3
SECTIONS = ('item_1', 'item_1A', 'item_7')
BSON_LIMIT = 16 * 1024 * 1024


def load_config():
    with open(os.path.join('edgar-crawler', 'config.json'), 'r') as f:
        return json.load(f)


@dataclass
class RunSummary:
    completed: int = 0
    skipped: int = 0
    missing_text: int = 0
    failures: dict[str, str] = field(default_factory=dict)
    verified_downloads: set[str] | None = None
    unidentified: int = 0

    def report(self):
        for identifier, reason in self.failures.items():
            logger.error("Failed %s: %s", identifier, reason)
        if self.unidentified:
            logger.error("Crawler reported %d additional failed downloads without identifiable accessions",
                         self.unidentified)
        if self.missing_text:
            logger.warning(
                "Missing text may be caused by stale quarterly SEC indices. "
                "Set edgar_crawler.skip_present_indices to false and rerun to refresh them."
            )
        logger.info("Completed: %d | Skipped: %d | Incomplete (missing text): %d | Failed: %d",
                    self.completed, self.skipped, self.missing_text, len(self.failures) + self.unidentified)
        return int(bool(self.missing_text or self.failures or self.unidentified))


def run_script(script):
    logger.info("Running %s", script)
    # Decline the crawler's interactive index retry prompt on unattended runs.
    try:
        result = subprocess.run([sys.executable, script], cwd='edgar-crawler',
                                input='n\n', text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
    except OSError as exc:
        raise RuntimeError(f"Could not run {script}: {exc}") from exc
    output = result.stdout or ''
    if result.returncode:
        detail = output.strip().splitlines()[-1] if output.strip() else 'no error details'
        raise RuntimeError(f"{script} exited with status {result.returncode}: {detail}")
    return output


def verified_downloads(config):
    root = Path('edgar-crawler/datasets')
    downloaded = set()
    metadata = root / config['filings_metadata_file']
    if metadata.exists():
        with metadata.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                if row['filename'] and (root / config['raw_filings_folder'] / row['filename']).is_file():
                    downloaded.add(Path(row['complete_text_file_link']).stem)

    return downloaded


def missing_downloads(config, downloaded):
    """Resolve silent crawl() failures using the same index rows as the crawler."""
    root = Path('edgar-crawler/datasets')
    ciks = set()
    for ticker in config['cik_tickers']:
        if str(ticker).isdigit():
            cik = ticker
        else:
            from edgar.reference.tickers import find_company_cik
            cik = find_company_cik(ticker)
        if cik is not None:
            ciks.add(str(int(cik)))

    for year in range(config['start_year'], config['end_year'] + 1):
        for quarter in config['quarters']:
            path = root / config['indices_folder'] / f'{year}_QTR{quarter}.tsv'
            if not path.is_file():
                continue
            with path.open(encoding='utf-8') as f:
                for line in f:
                    fields = line.split('|')
                    if len(fields) < 5 or fields[0] not in ciks or fields[2] not in config['filing_types']:
                        continue
                    accession = Path(fields[4]).stem
                    if accession not in downloaded:
                        yield accession


def download_filings(config, summary):
    output = run_script('edgar_crawler.py')
    if 'Could not download the following indices' in output:
        raise RuntimeError("edgar_crawler.py failed to download SEC indices")
    for ticker in re.findall(r'Could not find CIK for "([^"]+)"', output):
        summary.failures[ticker] = 'Crawler could not resolve ticker to CIK'

    partial = re.search(r'Downloaded (\d+) / (\d+) filings', output)
    if partial:
        successes, total = map(int, partial.groups())
        failed = {}
        for line in output.splitlines():
            if not any(marker in line for marker in (
                'Retries exceeded', 'failed due to network-related error', 'Can not crawl'
            )):
                continue
            match = re.search(r'([0-9]{10})-?([0-9]{2})-?([0-9]{6})(?![0-9])', line)
            if match:
                failed['-'.join(match.groups())] = line.strip()
        if len(failed) < total - successes:
            downloaded = verified_downloads(config)
            for accession in missing_downloads(config, downloaded):
                failed.setdefault(accession, 'Download missing from crawler metadata or raw files')
            # If index evidence is incomplete, only process confirmed downloads.
            summary.unidentified = max(0, total - successes - len(failed))
            if summary.unidentified:
                summary.verified_downloads = downloaded
        summary.failures.update(failed)
        if not successes:
            logger.error("edgar_crawler.py failed to download all %d requested filings", total)
            return False
    elif ('Filings metadata exported to' not in output
          and 'There are no more filings to download' not in output):
        detail = output.strip().splitlines()[-1] if output.strip() else 'no output'
        raise RuntimeError(f"edgar_crawler.py did not finish downloading: {detail}")

    output = run_script('extract_items.py')
    processed = re.search(r'(\d+) files were processed', output)
    if not processed or 'Item extraction is completed successfully' not in output:
        detail = output.strip().splitlines()[-1] if output.strip() else 'no output'
        raise RuntimeError(f"extract_items.py did not finish extraction: {detail}")

    failures = re.findall(r'Could not extract any item for ([^\r\n]+)', output)
    for filename in failures:
        identity = extract_identity(Path(filename.strip()))
        if not identity:
            raise RuntimeError(f"Cannot identify failed extraction for {filename}")
        summary.failures[identity[1]] = 'Could not extract any item'
    # The extractor counts attempts, including failures, but excludes existing files.
    if failures and len(failures) >= int(processed[1]):
        logger.error("extract_items.py failed for all %d attempted filings", len(failures))
        return False
    return True


CONCEPTS = {
    'revenue': (
        'us-gaap:Revenues',
        'us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax',
        'us-gaap:SalesRevenueNet',
    ),
    'net_income': ('us-gaap:NetIncomeLoss', 'us-gaap:ProfitLoss'),
    'total_assets': ('us-gaap:Assets',),
    'total_liabilities': ('us-gaap:Liabilities',),
    'operating_cash_flow': ('us-gaap:NetCashProvidedByUsedInOperatingActivities',),
}


def load_xbrl_instance(filing, cik):
    from edgar.xbrl import XBRLInstance

    class CompanyInstance(XBRLInstance):
        def parse_contexts(self, soup):
            # 2.32.0 records explicitMember only. Exclude typed dimensions and
            # other segment/scenario disclosures before that information is lost.
            super().parse_contexts(soup)
            for context in soup.find_all('context'):
                key = context.get('id')
                entity = self.contexts[key]['entity_id'] or ''
                if entity.strip().zfill(10) != cik or context.find(['segment', 'scenario']):
                    del self.contexts[key]

        def parse_facts(self, soup):
            super().parse_facts(soup)
            # The parser retains facts with unknown contexts. Drop them before DEI lookup.
            self.facts = self.facts[self.facts['context_id'].isin(self.contexts)]

    # Use the same instance attachment types as edgartools' XBRLAttachments.
    for attachment in reversed(filing.attachments.data_files or []):
        if attachment.document_type in ('XML', 'EX-101.INS'):
            return CompanyInstance.parse(attachment.download())
    return None


def is_full_year(start, end):
    try:
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    except (TypeError, ValueError):
        return False
    # Calendar years and 52/53-week fiscal years.
    return days in (364, 365, 366, 371)


def numeric_value(raw):
    from bson.decimal128 import Decimal128

    try:
        number = Decimal(str(raw))
        if not number.is_finite():
            return None
        if number == number.to_integral_value() and -(2**63) <= number < 2**63:
            return int(number)
        return Decimal128(number)
    except (DecimalException, ValueError):
        return None


def extract_xbrl_data(instance, report_date=None):
    period = instance.dei_facts.get('dei:DocumentPeriodEndDate', {}) if instance is not None else {}
    end = period.get('value') or report_date
    try:
        end = date.fromisoformat(str(end)).isoformat()
    except ValueError:
        end = None
    if report_date and str(report_date) != end:
        logger.warning("Conflicting fiscal year ends %s and %s", end, report_date)
        end = None
    start = period.get('start_date')
    if period.get('end_date') != end or not is_full_year(start, end):
        start = None

    extracted = {}
    for key, tags in CONCEPTS.items():
        balance = key in ('total_assets', 'total_liabilities')
        extracted[key] = None
        for tag in tags:
            if not end or instance is None:
                break
            facts = instance.query_facts(concept=tag)
            candidates = []
            for fact in facts.itertuples(index=False):
                if fact.dimensions != {} or fact.end_date != end:
                    continue
                # 2.32.0 can label instant contexts as period_type='duration'.
                if balance:
                    if fact.start_date is not None:
                        continue
                elif not is_full_year(fact.start_date, end) or (start and fact.start_date != start):
                    continue
                value = numeric_value(fact.value)
                if value is not None:
                    candidates.append((fact.start_date, value))
            if candidates:
                if all(candidate == candidates[0] for candidate in candidates):
                    extracted[key] = {'value': candidates[0][1], 'tag': tag, 'end_date': end}
                break
        if extracted[key] is None:
            logger.warning("No unambiguous company-wide %s for fiscal year ending %s", key, end)
    return extracted


def extract_identity(path):
    match = re.fullmatch(r'([0-9]{1,10})_10K_[0-9]{4}_([0-9]{10}-[0-9]{2}-[0-9]{6})', path.stem)
    if match:
        return match[1].zfill(10), match[2]


def read_sections(cik, accession):
    folder = Path('edgar-crawler/datasets/EXTRACTED_FILINGS')
    identity = (cik, accession)
    for path in folder.glob('*.json'):
        if extract_identity(path) != identity:
            continue
        with path.open(encoding='utf-8') as f:
            data = json.load(f)

        # The crawler keeps the original source filename and SEC links in the JSON.
        # Reject conflicts even if the extract itself was renamed to look correct.
        if str(data.get('cik', cik)).zfill(10) != cik or data.get('filing_type', '10-K') != '10-K':
            continue
        if data.get('filename') and extract_identity(Path(data['filename'])) != identity:
            continue
        links = ('complete_text_filing_link', 'filing_html_index', 'htm_filing_link')
        accession_pattern = rf"(?<![0-9])({accession}|{accession.replace('-', '')})(?![0-9])"
        if any(data.get(k) and not re.search(accession_pattern, data[k]) for k in links):
            continue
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
        return 'skipped'

    instance = load_xbrl_instance(filing, cik)

    document = {
        **key, **settings, 'ticker': ticker, 'company_name': company.name,
        'filing_date': filing.filing_date.isoformat(),
        'financial_data': extract_xbrl_data(instance, filing.report_date),
        'status': 'processing',
    }
    checked_upsert(filings, key, document)
    sections = read_sections(cik, filing.accession_no)
    counts = store_chunks(db['chunks'], key, sections, model, settings)
    for section, count in counts.items():
        if count == 1:
            logger.warning(
                "%s accession %s %s has only one chunk and may refer to another document",
                ticker, filing.accession_no, section,
            )
    document['chunk_counts'] = counts
    if any(counts.values()):
        document['status'] = 'complete'
    else:
        document['status'] = 'missing_text'
        logger.warning("No usable extracted text for %s accession %s", ticker, filing.accession_no)
    checked_upsert(filings, key, document)
    return document['status']


def process_company_filings(ticker, crawler_config, db, model, summary):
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
            if filing.accession_no in summary.failures:
                continue
            if summary.verified_downloads is not None and filing.accession_no not in summary.verified_downloads:
                logger.warning("Ignoring unverified download for %s %s", ticker, filing.accession_no)
                continue
            try:
                status = process_filing(db, ticker, company, filing, model, settings)
            except Exception as exc:
                summary.failures[filing.accession_no] = f"{ticker}: {exc}"
                continue
            if status == 'complete':
                summary.completed += 1
            elif status == 'skipped':
                summary.skipped += 1
            else:
                summary.missing_text += 1


def main():
    from edgar import set_identity
    from pymongo import MongoClient
    from sentence_transformers import SentenceTransformer

    config = load_config()
    logging.basicConfig(level=logging.INFO)
    crawler_config = config['edgar_crawler']
    set_identity(crawler_config['user_agent'])

    summary = RunSummary()
    try:
        if not download_filings(crawler_config, summary):
            return summary.report()

        mongodb = config.get('mongodb', {})
        client = MongoClient(mongodb.get('uri', 'mongodb://localhost:27017/'))
        try:
            db = client[mongodb.get('database', 'sec_filings_db')]
            ensure_indexes(db)
            model = SentenceTransformer(MODEL_NAME)
            for ticker in crawler_config['cik_tickers']:
                if ticker in summary.failures:
                    continue
                try:
                    process_company_filings(ticker, crawler_config, db, model, summary)
                except Exception as exc:
                    summary.failures[ticker] = str(exc)
        finally:
            client.close()
    except Exception as exc:
        summary.failures['pipeline'] = str(exc)
    return summary.report()


if __name__ == "__main__":
    sys.exit(main())
