import importlib
import json
import sys
from unittest.mock import ANY, MagicMock, Mock, patch

import pytest


def test_import_needs_no_config_or_runtime_dependencies(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delitem(sys.modules, 'sec_pipeline', raising=False)
    for name in ('edgar', 'pymongo', 'sentence_transformers'):
        monkeypatch.setitem(sys.modules, name, None)

    with patch('logging.basicConfig') as configure_logging, patch('subprocess.run') as run:
        importlib.import_module('sec_pipeline')
        configure_logging.assert_not_called()
        run.assert_not_called()


@pytest.mark.parametrize('settings, uri, database', [
    ({}, 'mongodb://localhost:27017/', 'sec_filings_db'),
    ({'mongodb': {'uri': 'mongodb://example.invalid/', 'database': 'test_db'}},
     'mongodb://example.invalid/', 'test_db'),
])
def test_main_initializes_runtime(monkeypatch, tmp_path, settings, uri, database):
    import sec_pipeline

    monkeypatch.chdir(tmp_path)
    crawler = {'user_agent': 'Test test@example.invalid', 'cik_tickers': ['TEST']}
    config_dir = tmp_path / 'edgar-crawler'
    config_dir.mkdir()
    (config_dir / 'config.json').write_text(json.dumps({'edgar_crawler': crawler, **settings}))

    edgar = Mock()
    mongo = MagicMock()
    transformers = Mock()
    monkeypatch.setitem(sys.modules, 'edgar', edgar)
    monkeypatch.setitem(sys.modules, 'pymongo', mongo)
    monkeypatch.setitem(sys.modules, 'sentence_transformers', transformers)
    download = Mock()
    process = Mock()
    monkeypatch.setattr(sec_pipeline, 'download_filings', download)
    monkeypatch.setattr(sec_pipeline, 'process_company_filings', process)

    sec_pipeline.main()

    edgar.set_identity.assert_called_once_with(crawler['user_agent'])
    mongo.MongoClient.assert_called_once_with(uri)
    client = mongo.MongoClient.return_value
    client.__getitem__.assert_called_once_with(database)
    db = client.__getitem__.return_value
    assert {c.args[0] for c in db.__getitem__.call_args_list} == {'filings', 'chunks'}
    transformers.SentenceTransformer.assert_called_once_with('all-MiniLM-L6-v2')
    download.assert_called_once_with(crawler, ANY)
    process.assert_called_once_with(
        'TEST', crawler, db, transformers.SentenceTransformer.return_value, ANY
    )
    client.close.assert_called_once_with()
