import json
import os
import subprocess
import sys

from edgar import *
from pymongo import MongoClient
import logging
from datetime import datetime
from sentence_transformers import SentenceTransformer

# Load configuration
with open(os.path.join('edgar-crawler', 'config.json'), 'r') as f:
    config = json.load(f)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set up SEC identity
set_identity(config['edgar_crawler']['user_agent'])

# MongoDB connection
client = MongoClient('mongodb://localhost:27017/')
db = client['sec_filings_db']
companies_collection = db['companies']

# Initialize SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')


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


def process_filing(company, filing):
    filing_date = filing.filing_date
    xbrl_data = filing.xbrl()

    company_name = filing.company
    print(company_name)

    if not xbrl_data:
        logger.warning(f"No XBRL data available for {company.name} filing from {filing_date}")
        return None

    financial_data = extract_xbrl_data(xbrl_data)
    text_sections = process_extracted_filing(company.cik, filing_date)

    return {
        'filing_date': filing_date.isoformat(),
        'financial_data': financial_data,
        'text_sections': text_sections
    }


def process_extracted_filing(cik, filing_date):
    extracted_filings_path = os.path.join('edgar-crawler', 'datasets', 'EXTRACTED_FILINGS')
    relevant_files = [f for f in os.listdir(extracted_filings_path) if f.startswith(f"{cik}_10K_")]
    relevant_files.sort(key=lambda x: datetime.strptime(x.split('_')[2], '%Y'), reverse=True)

    for file in relevant_files:
        file_date = datetime.strptime(file.split('_')[2], '%Y')
        if file_date.year <= filing_date.year:
            with open(os.path.join(extracted_filings_path, file), 'r') as f:
                extracted_data = json.load(f)

            text_sections = {}
            for section_name in ['item_1', 'item_1A', 'item_7']:
                if section_name in extracted_data:
                    text_sections[section_name] = {
                        'text': extracted_data[section_name],
                        'vector': model.encode(extracted_data[section_name]).tolist()
                    }

            return text_sections

    logger.warning(f"No suitable extracted filing found for CIK: {cik} on or before {filing_date.year}")
    return {}


def process_company_filings(ticker):
    logger.info(f"Processing filings for {ticker}")
    company = Company(ticker)
    company_name = company.name
    start_year = config['edgar_crawler']['start_year']
    end_year = config['edgar_crawler']['end_year']

    existing_company_data = companies_collection.find_one({'ticker': ticker}) or {'ticker': ticker, 'company_name': company_name, 'filings': []}
    existing_filing_dates = {filing['filing_date'] for filing in existing_company_data['filings']}

    new_filings = []
    for filing in company.get_filings(form='10-K', is_xbrl=True):
        if start_year <= filing.filing_date.year <= end_year and filing.filing_date.isoformat() not in existing_filing_dates:
            processed_filing = process_filing(company, filing)
            if processed_filing:
                new_filings.append(processed_filing)

    if new_filings:
        existing_company_data['filings'].extend(new_filings)
        existing_company_data['filings'].sort(key=lambda x: x['filing_date'], reverse=True)
        companies_collection.update_one({'ticker': ticker}, {'$set': existing_company_data}, upsert=True)
        logger.info(
            f"Updated {ticker} with {len(new_filings)} new filings. Total: {len(existing_company_data['filings'])}")
    else:
        logger.info(f"No new filings to process for {ticker}")


def main():
    download_filings()
    for ticker in config['edgar_crawler']['cik_tickers']:
        try:
            process_company_filings(ticker)
        except Exception as e:
            logger.error(f"Error processing {ticker}: {str(e)}")
    client.close()


if __name__ == "__main__":
    main()