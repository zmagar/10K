import json
import re
import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import sec_pipeline as pipeline


class Tokenizer:
    def num_special_tokens_to_add(self, pair):
        assert not pair
        return 2

    def __call__(self, text, *, add_special_tokens, truncation,
                 return_offsets_mapping=False, verbose=True):
        assert not add_special_tokens and not truncation
        offsets = [m.span() for m in re.finditer(r'\S+', text)]
        return {'offset_mapping': offsets, 'input_ids': list(range(len(offsets)))}


def test_windows_and_overlap():
    words = [str(i) for i in range(500)]
    chunks = list(pipeline.chunk_text(' '.join(words), Tokenizer(), 254, 32))
    assert [c.split() for c in chunks] == [words[:254], words[222:476], words[444:]]
    assert list(pipeline.chunk_text('  \n', Tokenizer(), 254, 32)) == []
    assert list(pipeline.chunk_text('  short\n', Tokenizer(), 254, 32)) == ['  short\n']


def test_prefers_word_boundaries():
    def character_tokens(text, **kwargs):
        spans = [m.span() for m in re.finditer(r'\S', text)]
        return {'offset_mapping': spans, 'input_ids': range(len(spans))}

    chunks = list(pipeline.chunk_text('abc def ghi jkl', character_tokens, 8, 2))
    assert chunks == ['abc def ', 'def ghi ', 'ghi jkl']


def test_shortening_keeps_all_text():
    def tokenizer(text, **kwargs):
        result = Tokenizer()(text, **kwargs)
        if not kwargs.get('return_offsets_mapping') and text.startswith('a '):
            result['input_ids'].append(99)
        return result

    text = 'a b c d e f g h'
    chunks = list(pipeline.chunk_text(text, tokenizer, 4, 1))
    assert chunks == ['a b c ', 'c d e f ', 'f g h']
    assert all(len(tokenizer(c, truncation=False, add_special_tokens=False)['input_ids']) <= 4
               for c in chunks)


def test_indexes():
    db = {'filings': Mock(), 'chunks': Mock()}
    pipeline.ensure_indexes(db)
    assert db['filings'].create_index.call_args_list == [
        call([('cik', 1), ('accession', 1)], unique=True),
        call([('ticker', 1), ('filing_date', -1)]),
    ]
    db['chunks'].create_index.assert_called_once_with([
        ('cik', 1), ('accession', 1), ('section', 1), ('chunk_index', 1)
    ], unique=True)


def test_bson_limit_prevents_write():
    collection = Mock()
    with pytest.raises(ValueError, match='BSON'):
        pipeline.checked_upsert(collection, {}, {'text': 'x' * (16 * 1024 * 1024)})
    collection.replace_one.assert_not_called()


class Collection:
    """In-memory stand-in for the small subset of PyMongo used here."""
    def __init__(self):
        self.docs = []

    def find_one(self, query):
        return next((d for d in self.docs if query.items() <= d.items()), None)

    def replace_one(self, query, document, upsert):
        assert upsert
        existing = self.find_one(query)
        if existing:
            self.docs.remove(existing)
        self.docs.append(document.copy())

    def delete_many(self, query):
        cutoff = query.pop('chunk_index')['$gte']
        self.docs = [d for d in self.docs if not (
            query.items() <= d.items() and d['chunk_index'] >= cutoff
        )]

    def count_documents(self, query):
        return sum(query.items() <= d.items() for d in self.docs)


@pytest.fixture
def run_pipeline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / 'edgar-crawler/datasets/EXTRACTED_FILINGS'
    folder.mkdir(parents=True)
    path = folder / '123_10K_2024_0000000123-24-000001.json'
    filing = Mock(filing_date=date(2024, 9, 1), accession_no='0000000123-24-000001')
    company = Mock(cik=123)
    company.name = 'Example'
    company.get_filings.return_value = [filing]
    monkeypatch.setitem(sys.modules, 'edgar', SimpleNamespace(Company=lambda ticker: company))
    monkeypatch.setattr(pipeline, 'load_xbrl_instance', lambda filing, cik: filing.xbrl())
    monkeypatch.setattr(pipeline, 'extract_xbrl_data', lambda data, report_date: {})
    model = Mock(tokenizer=Tokenizer(), max_seq_length=256)
    model.encode.side_effect = lambda texts: [Mock(tolist=lambda: [0.25] * 384) for _ in texts]
    db = {'filings': Collection(), 'chunks': Collection()}

    def run():
        pipeline.process_company_filings('TEST', {'start_year': 2024, 'end_year': 2024}, db, model)

    return SimpleNamespace(run=run, db=db, path=path, filing=filing, model=model)


@pytest.mark.parametrize('field,old', [
    ('model_name', 'previous'), ('chunk_size', 200), ('overlap', 10), ('schema_version', 1)
])
def test_skip_complete_and_reprocess_changed_settings(run_pipeline, field, old):
    r = run_pipeline
    r.path.write_text(json.dumps({'item_1': 'word ' * 255, 'item_7': 'sales'}))
    r.run()
    filings = r.db['filings'].docs
    chunks = r.db['chunks'].docs
    assert len(filings) == 1
    assert filings[0]['status'] == 'complete'
    assert filings[0]['chunk_counts'] == {'item_1': 2, 'item_1A': 0, 'item_7': 1}
    assert filings[0]['model_name'] == 'all-MiniLM-L6-v2'
    assert filings[0]['chunk_size'] == 254
    assert filings[0]['overlap'] == 32
    assert filings[0]['schema_version'] == 2
    assert all(d['cik'] == '0000000123' and d['accession'] == r.filing.accession_no
               for d in filings + chunks)
    assert [d['chunk_index'] for d in chunks] == [0, 1, 0]
    assert chunks[2]['text'] == 'sales'
    assert chunks[2]['vector'] == [0.25] * 384
    r.run()
    assert r.filing.xbrl.call_count == 1
    filings[0][field] = old
    r.run()
    assert r.filing.xbrl.call_count == 2
    assert len(filings) == 1 and filings[0][field] != old
    assert len(r.db['chunks'].docs) == 3


@pytest.mark.parametrize('data', [None, {}, {'item_1': '  ', 'item_7': None}])
def test_missing_text_is_retried(run_pipeline, caplog, data):
    r = run_pipeline
    if data is not None:
        r.path.write_text(json.dumps(data))
    r.run()
    assert r.db['filings'].docs[0]['status'] == 'missing_text'
    assert 'No usable extracted text' in caplog.text
    r.model.encode.assert_not_called()
    r.path.write_text(json.dumps({'item_1A': 'risks'}))
    r.run()
    assert r.db['filings'].docs[0]['status'] == 'complete'
    assert len(r.db['chunks'].docs) == 1


def test_interrupted_write_retries_and_removes_only_stale_chunks(run_pipeline):
    r = run_pipeline
    r.path.write_text(json.dumps({'item_1': 'word ' * 300, 'item_7': 'sales'}))
    chunks = r.db['chunks']
    replace = chunks.replace_one

    def interrupt(key, doc, upsert):
        if chunks.docs:
            raise RuntimeError('interrupted')
        replace(key, doc, upsert)

    chunks.replace_one = interrupt
    with pytest.raises(RuntimeError, match='interrupted'):
        r.run()
    assert len(chunks.docs) == 1
    assert r.db['filings'].docs[0]['status'] == 'processing'
    chunks.replace_one = replace
    r.run()
    assert len(chunks.docs) == 3
    other = [{**chunks.docs[1], 'accession': 'another'}, {**chunks.docs[1], 'cik': '0000000456'}]
    chunks.docs.extend(other)
    r.db['filings'].docs[0]['schema_version'] = 0
    r.path.write_text(json.dumps({'item_1': 'short'}))
    r.run()
    assert len(chunks.docs) == 3
    assert all(d in chunks.docs for d in other)
    assert chunks.find_one({'text': 'short'})['chunk_index'] == 0
    assert r.db['filings'].docs[0]['status'] == 'complete'


def test_count_mismatch_prevents_completion(run_pipeline):
    r = run_pipeline
    r.path.write_text(json.dumps({'item_1': 'business'}))
    r.db['chunks'].count_documents = Mock(return_value=0)
    with pytest.raises(RuntimeError, match='count'):
        r.run()
    assert r.db['filings'].docs[0]['status'] == 'processing'


def test_reprocessing_without_text_removes_old_chunks(run_pipeline):
    r = run_pipeline
    r.path.write_text(json.dumps({'item_1': 'business', 'item_7': 'sales'}))
    r.run()
    assert len(r.db['chunks'].docs) == 2
    r.db['filings'].docs[0]['schema_version'] = 0
    r.path.write_text('{}')
    r.run()
    assert r.db['chunks'].docs == []
    assert r.db['filings'].docs[0]['status'] == 'missing_text'


def test_special_tokens_reduce_content_budget(run_pipeline):
    r = run_pipeline
    r.model.max_seq_length = 128
    r.path.write_text(json.dumps({'item_1': 'word ' * 127}))
    r.run()
    assert r.db['filings'].docs[0]['chunk_size'] == 126
    assert len(r.db['chunks'].docs) == 2
