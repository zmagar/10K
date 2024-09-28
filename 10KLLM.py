import os
import json
import pymongo
import requests
from typing import Dict, Any, List
from bs4 import BeautifulSoup
from sec_edgar_downloader import Downloader


def extract_text_from_html(file_path: str) -> str:
    """Extract text content from HTML file."""
    with open(file_path, 'r', encoding='utf-8') as file:
        soup = BeautifulSoup(file, 'html.parser')
        return soup.get_text()


def split_text(text: str, max_chunk_size: int = 10000) -> List[str]:
    """Split the text into chunks of approximately equal size."""
    return [text[i:i + max_chunk_size] for i in range(0, len(text), max_chunk_size)]


def process_chunk_with_llm(chunk: str, model: str) -> Dict[str, Any]:
    prompt = f"""
    Extract the following information from this part of the 10-K filing:
    1. Financial Data (if present):
       - Total Revenue
       - Net Income
       - Total Assets
       - Total Liabilities
    2. Text Sections (if present):
       - Risk Factors (summarize key points)
       - Business Description (summarize key points)
       - Directors and Executive Officers (list names and positions)

    Present the information in a structured JSON format. If a section is not present in this chunk, omit it from the output.

    10-K Content:
    {chunk}
    """

    headers = {'Content-Type': 'application/json'}
    response = requests.post('http://192.168.0.227:11434/api/generate',
                             json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
                             headers=headers)

    if response.status_code != 200:
        raise Exception(f"Error from Ollama API: {response.status_code} - {response.text}")

    llm_output = response.json().get('response', '')

    try:
        return json.loads(llm_output)
    except json.JSONDecodeError:
        print(f"Failed to parse LLM output as JSON: {llm_output[:100]}...")
        return {}


def process_10k_with_llm(file_path: str, model: str) -> Dict[str, Any]:
    content = extract_text_from_html(file_path)
    chunks = split_text(content)
    results = []

    for chunk in chunks:
        chunk_result = process_chunk_with_llm(chunk, model)
        results.append(chunk_result)

    # Combine results from all chunks
    combined_result = {}
    for key in ['financial_data', 'risk_factors', 'business_description', 'directors_and_officers']:
        combined_result[key] = {}
        for result in results:
            if key in result:
                combined_result[key].update(result[key])

    return combined_result


def get_filing_date(file_path: str) -> str:
    """Extract filing date from the file name."""
    # The file path format is: .../AAPL/10-K/0000320193-23-000106/...
    # We can extract the date from the last folder name
    filing_folder = os.path.basename(os.path.dirname(file_path))
    date_part = filing_folder.split('-')[1:3]  # This gives us ['23', '000106']
    year = f"20{date_part[0]}"  # Assuming all dates are in the 2000s
    day_of_year = date_part[1]

    # Convert day of year to a date
    from datetime import datetime, timedelta
    date = datetime(int(year), 1, 1) + timedelta(int(day_of_year) - 1)
    return date.strftime("%Y-%m-%d")


# Function to store data in MongoDB
def store_in_mongodb(data):
    client = pymongo.MongoClient("mongodb://localhost:27017/")
    db = client["sec_filings_db"]
    collection = db["10k_data"]
    collection.insert_one(data)


def download_10k_filings(companies: List[str], num_filings: int = 1) -> None:
    downloader = Downloader("Al Cooper", "ab@aleksbondar.com", "sec-edgar-filings")
    for company in companies:
        downloader.get("10-K", company, limit=num_filings, download_details=True)


def process_downloaded_files(base_directory: str, model: str) -> None:
    for company in os.listdir(base_directory):
        company_dir = os.path.join(base_directory, company, "10-K")
        if os.path.isdir(company_dir):
            for filing_dir in os.listdir(company_dir):
                filing_path = os.path.join(company_dir, filing_dir)
                if os.path.isdir(filing_path):
                    html_file = os.path.join(filing_path, 'primary-document.html')
                    if os.path.exists(html_file):
                        try:
                            extracted_data = process_10k_with_llm(html_file, model)
                            extracted_data['company'] = company
                            extracted_data['filing_number'] = filing_dir
                            extracted_data['filing_date'] = get_filing_date(html_file)
                            store_in_mongodb(extracted_data)
                            print(f"Processed and stored data for {company} - {filing_dir}")
                        except Exception as e:
                            print(f"Error processing {html_file}: {str(e)}")


# Main execution flow
def main():
    companies = ["AAPL"]  # Example companies
    base_directory = "sec-edgar-filings"

    download_10k_filings(companies)
    process_downloaded_files(base_directory, "llama3.1:latest")


if __name__ == "__main__":
    main()
