import json
import os
import re
import requests
from edgar import *
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
import logging
import sys
from bs4 import BeautifulSoup
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Set up SEC identity
set_identity("ab@aleksbondar.com")

# MongoDB connection
MONGO_URI = 'mongodb://localhost:27017/'
DB_NAME = 'sec_filings_db'
COMPANIES_COLLECTION = 'companies'

# Ollama server settings
OLLAMA_URL = 'https://ollama.zmagar.com/api/generate'
OLLAMA_EMBED_URL = 'https://ollama.zmagar.com/api/embeddings'

# Path to the EXTRACTED_FILINGS folder
EXTRACTED_FILINGS_PATH = 'EXTRACTED_FILINGS'


def connect_to_mongodb():
    try:
        client = MongoClient(MONGO_URI)
        logger.info("Successfully connected to MongoDB")
        return client
    except ConnectionFailure:
        logger.error("Server not available")
        sys.exit("Failed to connect to MongoDB. Is it running?")


# Connect to MongoDB
client = connect_to_mongodb()
db = client[DB_NAME]
companies_collection = db[COMPANIES_COLLECTION]


def generate_embedding(text):
    try:
        response = requests.post(OLLAMA_EMBED_URL, json={
            "model": "nomic-embed-text",
            "prompt": text
        })
        if response.status_code == 200:
            return response.json()['embedding']
        else:
            logger.error(f"Failed to get embedding from Ollama: {response.text}")
            return None
    except requests.RequestException as e:
        logger.error(f"Error connecting to Ollama server for embedding: {str(e)}")
        return None


def generate_insight(company_data):
    # Prepare the financial data part of the prompt
    financial_prompt = f"Analyze the following financial data for {company_data['name']} ({company_data['ticker']}):\n\n"

    for filing in company_data['filings']:
        financial_prompt += f"Financial data for filing dated {filing['filing_date']}:\n"
        financial_prompt += json.dumps(filing['financial_data'], indent=2) + "\n\n"

    # Prepare the text sections part of the prompt
    text_sections_prompt = "Available text sections:\n"

    for filing in company_data['filings']:
        filing_date = filing['filing_date']
        text_sections_prompt += f"\nFiling date: {filing_date}\n"
        for section_name in filing['text_sections'].keys():
            text_sections_prompt += f"- {section_name}\n"

    # Combine the prompts
    full_prompt = f"{financial_prompt}\n{text_sections_prompt}\n"
    full_prompt += f"""Based on this data from {len(company_data['filings'])} filings, provide a brief business description
    and risk factors, and financial analysis highlighting:
    1. Key financial trends over time
    2. The company's financial strengths
    3. Potential areas of concern (including the ones derived from the text sections)

    Focus primarily on the financial data, but consider the presence or absence of specific text sections if it seems relevant."""

    # Send request to Ollama
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": "llama3.1",  # or whichever model you're using
            "prompt": full_prompt,
            "stream": False
        })

        if response.status_code == 200:
            return response.json()['response']
        else:
            logger.error(f"Failed to get response from Ollama: {response.text}")
            return None
    except requests.RequestException as e:
        logger.error(f"Error connecting to Ollama server: {str(e)}")
        return None


def download_and_process_filings(ticker):
    company = Company(ticker)
    filings = company.get_filings(form='10-K', is_xbrl=True).latest(n=5)

    company_data = {
        'ticker': ticker,
        'name': company.name,
        'filings': []
    }

    for filing in filings:
        try:
            filing_date = filing.filing_date.isoformat()
            logger.info(f"Processing filing for {ticker} dated {filing_date}")

            # Extract financial data from XBRL
            financial_data = extract_financial_data(filing)

            # Process text sections from extracted filings
            text_sections = process_extracted_filing(ticker, filing_date)

            filing_data = {
                'filing_date': filing_date,
                'financial_data': financial_data,
                'text_sections': text_sections
            }

            company_data['filings'].append(filing_data)
            logger.info(f"Processed filing for {ticker} dated {filing_date}")
        except Exception as e:
            logger.error(f"Error processing {ticker} filing from {filing_date}: {str(e)}")

    # Update or insert company data
    companies_collection.update_one(
        {'ticker': ticker},
        {'$set': company_data},
        upsert=True
    )
    logger.info(f"Updated company data for {ticker}")


def extract_financial_data(filing):
    xbrl_data = filing.xbrl()

    if not xbrl_data:
        logger.warning(f"No XBRL data available for filing from {filing.filing_date}")
        return None

    return extract_xbrl_data(xbrl_data)


def extract_xbrl_data(xbrl_data):
    xbrl_extracted = {}

    concepts_to_extract = {
        # Income Statement items
        'revenue': ['us-gaap:Revenues', 'us-gaap:SalesRevenueNet',
                    'us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax'],
        'cost_of_revenue': ['us-gaap:CostOfRevenue', 'us-gaap:CostOfGoodsAndServicesSold', 'us-gaap:CostOfSales'],
        'gross_profit': ['us-gaap:GrossProfit'],
        'operating_expenses': ['us-gaap:OperatingExpenses', 'us-gaap:OperatingCostsAndExpenses'],
        'operating_income': ['us-gaap:OperatingIncomeLoss'],
        'net_income': ['us-gaap:NetIncomeLoss', 'us-gaap:ProfitLoss'],
        'earnings_per_share_basic': ['us-gaap:EarningsPerShareBasic'],
        'earnings_per_share_diluted': ['us-gaap:EarningsPerShareDiluted'],

        # Balance Sheet items
        'total_assets': ['us-gaap:Assets'],
        'total_liabilities': ['us-gaap:Liabilities'],
        'total_equity': ['us-gaap:StockholdersEquity', 'us-gaap:PartnersCapital'],
        'cash_and_equivalents': ['us-gaap:CashAndCashEquivalentsAtCarryingValue'],
        'net_receivables': ['us-gaap:AccountsReceivableNetCurrent'],
        'inventory': ['us-gaap:InventoryNet'],
        'long_term_debt': ['us-gaap:LongTermDebtNoncurrent', 'us-gaap:LongTermDebt'],

        # Cash Flow items
        'operating_cash_flow': ['us-gaap:NetCashProvidedByUsedInOperatingActivities'],
        'investing_cash_flow': ['us-gaap:NetCashProvidedByUsedInInvestingActivities'],
        'financing_cash_flow': ['us-gaap:NetCashProvidedByUsedInFinancingActivities'],
        'capital_expenditures': ['us-gaap:PaymentsToAcquirePropertyPlantAndEquipment'],
    }

    for key, concepts in concepts_to_extract.items():
        value = get_xbrl_value(xbrl_data.instance, concepts)
        if value is not None:
            xbrl_extracted[key] = value

    return xbrl_extracted


def get_xbrl_value(xbrl_instance, concepts):
    for concept in concepts:
        facts = xbrl_instance.query_facts(concept=concept)
        if not facts.empty:
            most_recent_fact = facts.sort_values('end_date', ascending=False).iloc[0]
            return str(most_recent_fact['value'])
    return None


def process_extracted_filing(ticker, filing_date):
    # Convert filing_date to datetime object for easier comparison
    filing_date = datetime.fromisoformat(filing_date)

    # List all files in the EXTRACTED_FILINGS_PATH
    files = os.listdir(EXTRACTED_FILINGS_PATH)

    # Create a mapping of CIK to ticker
    cik_to_ticker = {
        '1652044': 'GOOGL',  # Alphabet Inc. (Google)
        '320193': 'AAPL',  # Apple Inc.
        '789019': 'MSFT',  # Microsoft Corporation
        # Add more mappings as needed
    }

    # Find the corresponding CIK for the ticker
    cik = next((cik for cik, t in cik_to_ticker.items() if t == ticker), None)

    if cik is None:
        logger.warning(f"No CIK found for ticker {ticker}")
        return {}

    # Filter files for the current CIK and form type
    relevant_files = [f for f in files if f.startswith(f"{cik}_10K_")]

    # Sort files by date (assuming date is the third part of the filename)
    relevant_files.sort(key=lambda x: datetime.strptime(x.split('_')[2], '%Y'), reverse=True)

    # Find the closest matching file
    closest_file = None
    for file in relevant_files:
        file_date = datetime.strptime(file.split('_')[2], '%Y')
        if file_date.year <= filing_date.year:
            closest_file = file
            break

    if closest_file is None:
        logger.warning(f"No suitable extracted filing found for {ticker} (CIK: {cik}) on or before {filing_date.year}")
        return {}

    extracted_filing_path = os.path.join(EXTRACTED_FILINGS_PATH, closest_file)

    try:
        with open(extracted_filing_path, 'r') as f:
            extracted_data = json.load(f)

        text_sections = {}
        # Define the sections we want to extract
        target_sections = ['item_1', 'item_1A', 'item_7']

        for section_name, section_text in extracted_data.items():
            # Check if the section name is in our target sections
            if section_name in target_sections and section_text:
                embedding = generate_embedding(section_text)
                if embedding:
                    text_sections[section_name] = {
                        'text': section_text,
                        'vector': embedding
                    }
                else:
                    logger.warning(
                        f"Failed to generate embedding for section {section_name} in {extracted_filing_path}")

        logger.info(f"Successfully processed sections 1, 1A, and 7 for {ticker} (CIK: {cik}) from file {closest_file}")
        return text_sections
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON from {extracted_filing_path}")
    except Exception as e:
        logger.error(f"Error processing {extracted_filing_path}: {str(e)}")

    return {}


def process_company_insights(db, ticker):
    company_data = db[COMPANIES_COLLECTION].find_one({'ticker': ticker})
    if company_data and len(company_data['filings']) >= 1:
        logger.info(f"Generating insights for {ticker}")
        insight = generate_insight(company_data)
        if insight:
            print(f"\nInsights for {company_data['name']} ({ticker}):")
            print(insight)

            # Store the insights in the database
            db[COMPANIES_COLLECTION].update_one(
                {'ticker': ticker},
                {'$set': {'latest_insight': insight}}
            )
        else:
            logger.warning(f"Failed to generate insights for {ticker}")
    else:
        logger.warning(f"Insufficient data found for {ticker}")


def main():
    companies = ['AAPL', 'GOOGL', 'MSFT']

    for ticker in companies:
        try:
            # Download and process filings
            download_and_process_filings(ticker)

            # Generate and store insights
            process_company_insights(db, ticker)
        except Exception as e:
            logger.error(f"Error processing {ticker}: {str(e)}")

    client.close()


if __name__ == "__main__":
    main()