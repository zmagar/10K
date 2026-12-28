import logging
import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

import sec_pipeline as pipeline

FIRST = '0000000123-24-000001'
SECOND = '0000000123-24-000002'
NO_NEW = 'There are no more filings to download for the given years, quarters and companies'
DOWNLOADED = 'Filings metadata exported to datasets/metadata.csv'
EXTRACTED = 'Item extraction is completed successfully.\n2 files were processed.'
FAILED_ITEM = f'Could not extract any item for /raw/123_10K_2024_{FIRST}.htm\n'


def result(output, code=0):
    return SimpleNamespace(stdout=output, returncode=code)


@pytest.fixture
def runtime(monkeypatch, tmp_path, caplog):
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO, logger='sec_pipeline')
    config = dict(user_agent='test', cik_tickers=['123'], start_year=2024, end_year=2024,
                  filing_types=['10-K'], quarters=[1], indices_folder='indices',
                  filings_metadata_file='metadata.csv', raw_filings_folder='raw')
    monkeypatch.setattr(pipeline, 'load_config', lambda: {'edgar_crawler': config})
    run = Mock()
    monkeypatch.setattr(pipeline.subprocess, 'run', run)
    filings = [Mock(accession_no=a, filing_date=date(2024, 3, 1)) for a in (FIRST, SECOND)]
    company = Mock(cik=123)
    company.get_filings.return_value = filings
    edgar = Mock()
    edgar.Company.return_value = company
    monkeypatch.setitem(sys.modules, 'edgar', edgar)
    monkeypatch.setitem(sys.modules, 'pymongo', MagicMock())
    model = Mock(max_seq_length=256)
    model.tokenizer.num_special_tokens_to_add.return_value = 2
    monkeypatch.setitem(sys.modules, 'sentence_transformers',
                        SimpleNamespace(SentenceTransformer=Mock(return_value=model)))
    process = Mock(return_value='complete')
    monkeypatch.setattr(pipeline, 'process_filing', process)
    return SimpleNamespace(run=run, process=process, filings=filings, cwd=tmp_path)


@pytest.mark.parametrize('results,reason', [
    ([result('connection refused', 2)], 'edgar_crawler.py exited with status 2: connection refused'),
    ([result(DOWNLOADED), result('parse error', 1)], 'extract_items.py exited with status 1: parse error'),
    ([result('Failed downloading "company_tickers.json"')], 'Failed downloading'),
    ([result('Could not download the following indices:\n[2024_QTR1.tsv]')], 'SEC indices'),
    ([result(NO_NEW), result('No such file "metadata.csv"')], 'No such file'),
    ([result(f'Retries exceeded, could not download "{FIRST}"\nDownloaded 0 / 1 filings.')],
     'failed to download all'),
    ([result(DOWNLOADED), result(FAILED_ITEM + EXTRACTED.replace('2 files', '1 files'))],
     'failed for all'),
])
def test_fatal_failure_stops_before_old_files(runtime, caplog, results, reason):
    runtime.run.side_effect = results
    assert pipeline.main() == 1
    assert runtime.run.call_count == len(results)
    runtime.process.assert_not_called()
    sys.modules['pymongo'].MongoClient.assert_not_called()
    assert reason in caplog.text
    assert 'Completed: 0 | Skipped: 0 | Incomplete (missing text): 0 | Failed: 1' in caplog.text


def test_no_new_filings_and_skipped_extraction_succeed(runtime, caplog):
    runtime.run.side_effect = [result(NO_NEW), result(EXTRACTED.replace('2 files', '0 files'))]
    runtime.process.side_effect = ['skipped', 'skipped']
    assert pipeline.main() == 0
    assert pipeline.Path.cwd() == runtime.cwd
    for invocation, script in zip(runtime.run.call_args_list, ['edgar_crawler.py', 'extract_items.py'], strict=True):
        assert invocation.args[0] == [sys.executable, script]
        assert invocation.kwargs['cwd'] == 'edgar-crawler'
    assert 'Completed: 0 | Skipped: 2 | Incomplete (missing text): 0 | Failed: 0' in caplog.text


@pytest.mark.parametrize('failed_stage', ['download', 'extraction'])
def test_partial_failure_never_processes_old_extract(runtime, caplog, failed_stage):
    if failed_stage == 'download':
        reason = 'Can not crawl "Period of Report"'
        output = f'{reason} for https://example.invalid/{FIRST}-index.html\nDownloaded 1 / 2 filings.'
        runtime.run.side_effect = [result(output), result(EXTRACTED)]
    else:
        reason = 'Could not extract any item'
        runtime.run.side_effect = [result(DOWNLOADED), result(FAILED_ITEM + EXTRACTED)]
    assert pipeline.main() == 1
    runtime.process.assert_called_once()
    assert runtime.process.call_args.args[3] is runtime.filings[1]
    assert f'Failed {FIRST}: {reason}' in caplog.text
    assert 'Completed: 1 | Skipped: 0 | Incomplete (missing text): 0 | Failed: 1' in caplog.text


def test_silent_partial_download_reconciled_with_index(runtime, caplog):
    root = runtime.cwd / 'edgar-crawler/datasets'
    (root / 'indices').mkdir(parents=True)
    (root / 'raw').mkdir()
    (root / 'indices/2024_QTR1.tsv').write_text(''.join(
        f'123|Example|10-K|2024-03-01|edgar/data/123/{a}.txt|{a}-index.html\n'
        for a in (FIRST, SECOND)))
    (root / 'metadata.csv').write_text(
        f'filename,complete_text_file_link\nsecond.htm,https://example.invalid/{SECOND}.txt\n')
    (root / 'raw/second.htm').write_text('new')
    runtime.run.side_effect = [result(DOWNLOADED + '\nDownloaded 1 / 2 filings.'), result(EXTRACTED)]
    assert pipeline.main() == 1
    assert f'Failed {FIRST}: Download missing' in caplog.text
    runtime.process.assert_called_once()
    assert runtime.process.call_args.args[3] is runtime.filings[1]


def test_processing_failure_does_not_skip_next_filing(runtime, caplog):
    runtime.run.side_effect = [result(DOWNLOADED), result(EXTRACTED)]
    runtime.process.side_effect = [ValueError('bad XBRL'), 'complete']
    assert pipeline.main() == 1
    assert f'Failed {FIRST}: 123: bad XBRL' in caplog.text
    assert 'Completed: 1 | Skipped: 0 | Incomplete (missing text): 0 | Failed: 1' in caplog.text


def test_reports_each_failed_filing_after_processing(runtime, caplog):
    third = '0000000123-24-000003'
    runtime.filings.append(Mock(accession_no=third, filing_date=date(2024, 4, 1)))
    runtime.run.side_effect = [
        result(f'Retries exceeded, could not download "123_10K_2024_{FIRST}.htm"\n'
               'Downloaded 2 / 3 filings.'),
        result(FAILED_ITEM.replace(FIRST, SECOND) + EXTRACTED),
    ]
    assert pipeline.main() == 1
    runtime.process.assert_called_once()
    assert runtime.process.call_args.args[3].accession_no == third
    assert f'Failed {FIRST}: Retries exceeded' in caplog.text
    assert f'Failed {SECOND}: Could not extract any item' in caplog.text
    assert caplog.messages[-1] == 'Completed: 1 | Skipped: 0 | Incomplete (missing text): 0 | Failed: 2'


def test_incomplete_index_only_allows_verified_downloads(runtime, caplog):
    root = runtime.cwd / 'edgar-crawler/datasets'
    (root / 'raw').mkdir(parents=True)
    (root / 'metadata.csv').write_text(
        f'filename,complete_text_file_link\nsecond.htm,https://example.invalid/{SECOND}.txt\n')
    (root / 'raw/second.htm').write_text('new')
    runtime.run.side_effect = [result('Downloaded 1 / 2 filings.'), result(EXTRACTED)]
    assert pipeline.main() == 1
    runtime.process.assert_called_once()
    assert runtime.process.call_args.args[3] is runtime.filings[1]
    assert 'without identifiable accessions' in caplog.text
    assert 'Completed: 1 | Skipped: 0 | Incomplete (missing text): 0 | Failed: 1' in caplog.text


def test_missing_text_makes_no_new_downloads_incomplete(runtime, caplog):
    runtime.run.side_effect = [result(NO_NEW), result(EXTRACTED.replace('2 files', '0 files'))]
    runtime.process.side_effect = ['missing_text', 'complete']
    assert pipeline.main() == 1
    assert 'stale quarterly SEC indices' in caplog.text
    assert 'skip_present_indices to false' in caplog.text
    assert caplog.messages[-1] == 'Completed: 1 | Skipped: 0 | Incomplete (missing text): 1 | Failed: 0'


def test_crawler_launch_error_stops_run(runtime, caplog):
    runtime.run.side_effect = FileNotFoundError('missing crawler directory')
    assert pipeline.main() == 1
    assert 'Could not run edgar_crawler.py: missing crawler directory' in caplog.text
    runtime.process.assert_not_called()
    sys.modules['pymongo'].MongoClient.assert_not_called()


def test_model_failure_closes_database(runtime, caplog):
    runtime.run.side_effect = [result(NO_NEW), result(EXTRACTED)]
    sys.modules['sentence_transformers'].SentenceTransformer.side_effect = RuntimeError('model unavailable')
    assert pipeline.main() == 1
    sys.modules['pymongo'].MongoClient.return_value.close.assert_called_once_with()
    runtime.process.assert_not_called()
    assert 'model unavailable' in caplog.text


def test_unresolved_ticker_and_company_error_do_not_block_next_ticker(runtime, caplog):
    config = pipeline.load_config()['edgar_crawler']
    config['cik_tickers'] = ['UNKNOWN', 'BAD', 'GOOD']
    runtime.run.side_effect = [result('Could not find CIK for "UNKNOWN"\n' + NO_NEW), result(EXTRACTED)]
    company = sys.modules['edgar'].Company
    company.side_effect = [RuntimeError('company unavailable'), company.return_value]
    assert pipeline.main() == 1
    assert [c.args[0] for c in company.call_args_list] == ['BAD', 'GOOD']
    assert 'Failed UNKNOWN: Crawler could not resolve ticker to CIK' in caplog.text
    assert 'Failed BAD: company unavailable' in caplog.text
    assert caplog.messages[-1] == 'Completed: 2 | Skipped: 0 | Incomplete (missing text): 0 | Failed: 2'


def test_ticker_reconciliation_requires_raw_file_and_filters_index(runtime, monkeypatch):
    lookup = Mock(return_value=123)
    monkeypatch.setitem(sys.modules, 'edgar.reference.tickers', SimpleNamespace(find_company_cik=lookup))
    config = pipeline.load_config()['edgar_crawler']
    config['cik_tickers'] = ['TEST']
    root = runtime.cwd / 'edgar-crawler/datasets'
    (root / 'indices').mkdir(parents=True)
    (root / 'metadata.csv').write_text(
        f'filename,complete_text_file_link\nmissing.htm,https://example.invalid/{FIRST}.txt\n')
    (root / 'indices/2024_QTR1.tsv').write_text(
        f'123|Test|10-K|2024-01-01|data/{FIRST}.txt|index.html\n'
        f'123|Test|10-Q|2024-03-01|data/{SECOND}.txt|index.html\n'
        f'456|Other|10-K|2024-02-01|data/{SECOND}.txt|index.html\n')
    runtime.run.side_effect = [result('Downloaded 1 / 2 filings.'), result(EXTRACTED)]
    assert pipeline.main() == 1
    lookup.assert_called_once_with('TEST')
    runtime.process.assert_called_once()
    assert runtime.process.call_args.args[3] is runtime.filings[1]
