from unittest.mock import Mock

import pytest
from bson import BSON, Decimal128

from sec_pipeline import extract_xbrl_data, load_xbrl_instance

END = '2024-09-28'
START = '2023-10-01'
CONTRACT = 'RevenueFromContractWithCustomerExcludingAssessedTax'


def context(name, start=START, end=END, segment='', scenario='', cik='0000320193'):
    period = (f'<startDate>{start}</startDate><endDate>{end}</endDate>'
              if start else f'<instant>{end}</instant>')
    return f"""<context id="{name}">
        <entity><identifier scheme="sec">{cik}</identifier>{segment}</entity>
        <period>{period}</period>{scenario}
    </context>"""


def fact(tag, value, ref='fy'):
    return f'<us-gaap:{tag} contextRef="{ref}" unitRef="USD">{value}</us-gaap:{tag}>'


def parse(facts, start=START, include_period=True):
    # Exercise edgartools 2.32.0's actual parser with a mocked attachment.
    period = (f'<dei:DocumentPeriodEndDate contextRef="fy">{END}</dei:DocumentPeriodEndDate>'
              if include_period else '')
    segment = '<segment><d:explicitMember dimension="Region">West</d:explicitMember></segment>'
    scenario = '<scenario><d:typedMember dimension="Product"><id>1</id></d:typedMember></scenario>'
    xml = f"""<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:us-gaap="urn:gaap"
                    xmlns:dei="urn:dei" xmlns:d="http://xbrl.org/2006/xbrldi">
        {context('fy', start)}
        {context('other_start', '2023-09-30')}
        {context('quarter', '2024-06-30')}
        {context('prior', '2022-09-25', '2023-09-30')}
        {context('prior_end', None, '2023-09-30')}
        {context('end', None)}
        {context('region', segment=segment)}
        {context('product', scenario=scenario)}
        {context('division', None, segment=segment)}
        {context('other_entity', cik='123')}
        {period}
        {facts}
    </xbrl>"""
    filing = Mock()
    attachment = Mock(document_type='EX-101.INS')
    attachment.download.return_value = xml
    filing.attachments.data_files = [attachment]
    return load_xbrl_instance(filing, '0000320193')


def test_fiscal_year_and_instant_balances():
    facts = ''
    tags = {
        'revenue': CONTRACT,
        'net_income': 'NetIncomeLoss',
        'operating_cash_flow': 'NetCashProvidedByUsedInOperatingActivities',
        'total_assets': 'Assets',
        'total_liabilities': 'Liabilities',
    }
    for key, tag in tags.items():
        balance = key.startswith('total_')
        invalid = ['division', 'prior_end', 'fy'] if balance else [
            'region', 'product', 'other_entity', 'quarter', 'prior', 'end', 'other_start'
        ]
        facts += ''.join(fact(tag, 99, ref) for ref in invalid)
        facts += fact(tag, 391035000000, 'end' if balance else 'fy')
    instance = parse(facts)
    assert {'dimensions', 'value', 'start_date', 'end_date'} <= set(instance.facts.columns)
    result = extract_xbrl_data(instance)
    for key, tag in tags.items():
        assert result[key] == {'value': 391035000000, 'tag': f'us-gaap:{tag}', 'end_date': END}
    BSON.encode(result)


@pytest.mark.parametrize('ref', ['region', 'product', 'other_entity', 'quarter', 'prior', 'end'])
def test_no_fallback_to_invalid_fact(ref):
    assert extract_xbrl_data(parse(fact(CONTRACT, 100, ref)))['revenue'] is None


@pytest.mark.parametrize('first,second,expected', [
    ('fy', 'fy', 'Revenues'),
    ('region', 'fy', CONTRACT),
    ('quarter', 'prior', 'SalesRevenueNet'),
])
def test_revenue_priority_after_filtering(first, second, expected):
    instance = parse(fact('SalesRevenueNet', 3) + fact(CONTRACT, 2, second)
                     + fact('Revenues', 1, first))
    assert extract_xbrl_data(instance)['revenue']['tag'] == f'us-gaap:{expected}'


def test_missing_and_invalid_values_are_null_and_logged(caplog):
    result = extract_xbrl_data(parse(fact('Revenues', '') + fact('NetIncomeLoss', 'NaN')
                                     + fact('Assets', 'invalid', 'end')))
    assert result == dict.fromkeys(['revenue', 'net_income', 'total_assets',
                                    'total_liabilities', 'operating_cash_flow'])
    for key in result:
        assert key in caplog.text


def test_missing_period_does_not_guess_from_latest_fact():
    instance = parse(fact('Assets', 123, 'end') + fact('Revenues', 123), include_period=False)
    assert all(value is None for value in extract_xbrl_data(instance).values())


def test_zero_negative_and_decimal_values_in_53_week_year():
    result = extract_xbrl_data(parse(fact('Revenues', 0) + fact('NetIncomeLoss', -10)
                                     + fact('Assets', '123.45', 'end'), start='2023-09-24'))
    assert result['revenue']['value'] == 0
    assert result['net_income']['value'] == -10
    assert result['total_assets']['value'] == Decimal128('123.45')


def test_conflicting_values_are_not_guessed():
    assert extract_xbrl_data(parse(fact('Revenues', 1) + fact('Revenues', 2)))['revenue'] is None


def test_filing_report_date_supplies_missing_dei_period():
    instance = parse(fact('Assets', 123, 'end'), include_period=False)
    assert extract_xbrl_data(instance, END)['total_assets']['value'] == 123


def test_conflicting_report_date_rejects_facts():
    instance = parse(fact('Revenues', 123))
    assert extract_xbrl_data(instance, '2023-09-30')['revenue'] is None


def test_no_instance_logs_missing_figures(caplog):
    assert all(value is None for value in extract_xbrl_data(None, END).values())
    assert 'revenue' in caplog.text


@pytest.mark.parametrize('year', [2023, 2024])
def test_calendar_year_profit_loss_fallback_and_identical_duplicates(year):
    start, end = f'{year}-01-01', f'{year}-12-31'
    facts = (context('annual', start, end)
             + context('q4', f'{year}-10-01', end)
             + fact('NetIncomeLoss', 100, 'q4')
             + fact('ProfitLoss', 500, 'annual') * 2)
    result = extract_xbrl_data(parse(facts, include_period=False), end)
    assert result['net_income'] == {'tag': 'us-gaap:ProfitLoss', 'value': 500, 'end_date': end}
