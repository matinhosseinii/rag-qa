"""CLI exit-code regression tests. No model calls or runtime services."""
import json
from unittest.mock import Mock

import pytest

from benchmarks.generation_evaluation import runner
from benchmarks.generation_evaluation.dataset import CASE_IDS, SHA256, DatasetError, load_dataset
from rag.config import get_settings


def case_row(case, outcome='ok'):
    return {'case_id': case['case_id'], 'outcome': outcome, 'expected_status': case['expected_status'],
        'response': {'status': case['expected_status']} if outcome == 'ok' else None,
        'status_agreement': outcome == 'ok', 'duration_seconds': 0.01}


@pytest.mark.parametrize('scenario,expected_exit', [('complete', 0), ('case_failed', 1), ('missing_case', 1), ('late_error', 1)])
def test_main_exit_status_and_failure_artifacts(tmp_path, monkeypatch, capsys, scenario, expected_exit):
    data, digest = load_dataset(allow_draft=True)
    monkeypatch.setattr(runner, 'RESULTS_ROOT', tmp_path)
    monkeypatch.setattr('sys.argv', ['runner', '--allow-draft'])
    monkeypatch.setattr(runner.os, 'umask', lambda _: 0)
    monkeypatch.setattr(runner.logging, 'disable', lambda _: None)
    monkeypatch.setattr(runner, 'configuration', lambda _: {})
    configured = get_settings()
    monkeypatch.setattr('rag.config.Settings', lambda: configured)
    async def evaluate(data, settings, directory, report):
        rows = [case_row(c) for c in data['cases']]
        if scenario == 'case_failed':
            rows[0] = case_row(data['cases'][0], 'generation_failure')
        if scenario == 'missing_case':
            rows.pop()
        report['cases'] = rows
        report['status'] = 'complete'  # Main must independently enforce coverage/errors.
        (directory / 'individual-output.json').write_text('{"preserve": true}')
        if scenario == 'late_error':
            raise RuntimeError('private-error-body')
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    assert runner.main() == expected_exit
    directory = next(tmp_path.glob('run-*'))
    report = json.loads((directory / 'report.json').read_text())
    expected_status = 'complete' if expected_exit == 0 else 'incomplete'
    assert report['status'] == expected_status
    assert f'Run status: {expected_status}' in capsys.readouterr().out
    assert report['dataset_sha256'] == digest == SHA256
    assert report['evaluation_stage'] == 'pilot/draft'
    assert (directory / 'summary.md').is_file() and (directory / 'worksheet.json').is_file()
    assert (directory / 'individual-output.json').is_file()
    assert 'private-error-body' not in (directory / 'report.json').read_text()
    if scenario == 'complete':
        statuses = {row['response']['status'] for row in report['cases']}
        assert {'partial', 'conflicting_evidence', 'insufficient_evidence'} <= statuses


def test_invalid_dataset_is_nonzero_and_retains_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, 'RESULTS_ROOT', tmp_path)
    monkeypatch.setattr('sys.argv', ['runner', '--allow-draft'])
    monkeypatch.setattr(runner.os, 'umask', lambda _: 0)
    monkeypatch.setattr(runner.logging, 'disable', lambda _: None)
    monkeypatch.setattr(runner, 'load_dataset', Mock(side_effect=DatasetError('private-input')))
    evaluate = Mock(side_effect=AssertionError('No generation on invalid inputs'))
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    assert runner.main() == 1
    evaluate.assert_not_called()
    report_path = next(tmp_path.glob('run-*/report.json'))
    report = json.loads(report_path.read_text())
    assert report['status'] == 'incomplete' and report['cases'] == []
    assert 'Run status: incomplete' in capsys.readouterr().out


def test_missing_draft_opt_in_never_generates(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'RESULTS_ROOT', tmp_path)
    monkeypatch.setattr('sys.argv', ['runner'])
    monkeypatch.setattr(runner.os, 'umask', lambda _: 0)
    monkeypatch.setattr(runner.logging, 'disable', lambda _: None)
    evaluate = Mock()
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    assert runner.main() == 1
    evaluate.assert_not_called()
    assert next(tmp_path.glob('run-*/report.json')).is_file()


def test_success_requires_all_unique_cases_and_no_run_error():
    rows = [{'case_id': key, 'outcome': 'ok'} for key in CASE_IDS]
    report = {'cases': rows}
    assert runner.finalize_status(report) == 0
    report['run_error'] = 'failure_after_case_processing'
    assert runner.finalize_status(report) == 1 and report['status'] == 'incomplete'
    report.pop('run_error')
    rows[-1] = rows[0]
    assert runner.finalize_status(report) == 1
