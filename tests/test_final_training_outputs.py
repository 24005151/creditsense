"""Protect frozen outputs before any dataset read or model fitting."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.model import train_final_model as training


def snapshots(folder):
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in folder.rglob('*') if path.is_file()}


def refuse_training_work(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError('An output collision must be refused before CSV reads, fitting or writes.')
    monkeypatch.setattr(training.pd, 'read_csv', refuse)
    monkeypatch.setattr(training, 'held_out_predictions', refuse)
    monkeypatch.setattr(training, 'fit_final', refuse)
    monkeypatch.setattr(training.joblib, 'dump', refuse)


@pytest.mark.parametrize('collision', ['model', 'seed', 'report', 'report_file', 'model_symlink',
                                       'report_symlink', 'parent_alias_seed', 'dangling_model_symlink'])
def test_existing_outputs_are_preserved_before_any_training_work(tmp_path, monkeypatch, collision):
    model = tmp_path/'new-model.joblib'
    report = tmp_path/'new-report'
    if collision == 'model':
        model.write_bytes(b'original predictor')
    elif collision == 'seed':
        (tmp_path/training.SEED_MODELS_PATH.name).write_bytes(b'original seed models')
    elif collision == 'report':
        report.mkdir()
        (report/'notes.md').write_text('original report')
    elif collision == 'report_file':
        report.write_bytes(b'a file already occupies this path')
    elif collision == 'model_symlink':
        target = tmp_path/'previous-model.joblib'
        target.write_bytes(b'original predictor')
        model.symlink_to(target)
    elif collision == 'report_symlink':
        target = tmp_path/'previous-report'
        target.mkdir()
        (target/'result.json').write_text('{"kept": true}')
        report.symlink_to(target, target_is_directory=True)
    elif collision == 'parent_alias_seed':
        target = tmp_path/'real-model-directory'
        target.mkdir()
        (target/training.SEED_MODELS_PATH.name).write_bytes(b'original seed models')
        alias = tmp_path/'models-alias'
        alias.symlink_to(target, target_is_directory=True)
        model = alias/'new-model.joblib'
    elif collision == 'dangling_model_symlink':
        model.symlink_to(tmp_path/'missing-target.joblib')
    before = snapshots(tmp_path)
    refuse_training_work(monkeypatch)
    with pytest.raises(FileExistsError, match='fresh.*model-path.*report-dir'):
        training.run(tmp_path/'development.csv', report, model)
    assert snapshots(tmp_path) == before
    if collision == 'dangling_model_symlink':
        assert model.is_symlink() and not model.exists()


def test_reserved_input_rejection_takes_priority_over_outputs_and_date(tmp_path, monkeypatch):
    model = tmp_path/'existing.joblib'
    model.write_bytes(b'original predictor')
    refuse_training_work(monkeypatch)
    with pytest.raises(ValueError, match='(?i)reserved.*test'):
        training.run(tmp_path/'test.csv', tmp_path/'report', model, review_date='invalid')
    assert model.read_bytes() == b'original predictor'
    assert not (tmp_path/'report').exists()


def test_fresh_outputs_are_resolved_without_creating_directories(tmp_path):
    report = tmp_path/'reports'/'version-two'
    model = tmp_path/'models'/'version-two'/'model.joblib'
    result = training.validate_output_paths(report, model)
    assert result == (report.resolve(), model.resolve(), (model.parent/training.SEED_MODELS_PATH.name).resolve())
    assert not report.exists() and not model.parent.exists()


def test_an_empty_report_directory_can_be_used(tmp_path):
    report = tmp_path/'empty-report'
    report.mkdir()
    assert training.validate_output_paths(report, tmp_path/'models'/'model.joblib')[0] == report.resolve()
    assert list(report.iterdir()) == []


@pytest.mark.parametrize('collision', ['model_is_seed', 'model_is_report', 'model_is_policy', 'report_below_model'])
def test_conflicting_new_output_paths_are_refused_before_training(tmp_path, monkeypatch, collision):
    report = tmp_path/'report'
    model = tmp_path/'model.joblib'
    if collision == 'model_is_seed':
        model = tmp_path/training.SEED_MODELS_PATH.name
    elif collision == 'model_is_report':
        model = report
    elif collision == 'model_is_policy':
        model = report/'final_model_policy.json'
    elif collision == 'report_below_model':
        report = model/'report'
    refuse_training_work(monkeypatch)
    with pytest.raises(ValueError, match='output paths conflict'):
        training.run(tmp_path/'development.csv', report, model)
    assert not list(tmp_path.iterdir())


def test_review_date_uses_europe_london_even_across_utc_midnight(monkeypatch):
    class FrozenClock:
        @staticmethod
        def now(zone):
            assert zone.key == 'Europe/London'
            return datetime(2026, 6, 30, 23, 30, tzinfo=ZoneInfo('UTC')).astimezone(zone)
    monkeypatch.setattr(training, 'datetime', FrozenClock)
    assert training.resolve_review_date() == '2026-07-01'
    assert training.resolve_review_date('2026-11-27') == '2026-11-27'
    with pytest.raises(ValueError):
        training.resolve_review_date('2026-02-31')


@pytest.mark.parametrize('review_date', [None, '2026-11-27'])
def test_cli_passes_version_paths_and_optional_date_to_run(tmp_path, monkeypatch, capsys, review_date):
    captured = {}
    def fake_run(train_file, **kwargs):
        captured.update(train_file=train_file, **kwargs)
        return {'policy': {'cutoff': .55, 'held_out': {'tp': 1, 'fp': 0, 'fn': 1}}}
    monkeypatch.setattr(training, 'run', fake_run)
    command = ['--train-file', str(tmp_path/'development.csv'), '--model-path', str(tmp_path/'model.joblib'),
               '--report-dir', str(tmp_path/'version-report')]
    if review_date is not None:
        command.extend(['--review-date', review_date])
    training.main(command)
    assert captured == {'train_file': tmp_path/'development.csv', 'model_path': tmp_path/'model.joblib',
                        'report_dir': tmp_path/'version-report', 'review_date': review_date}
    assert 'Cutoff 0.550000' in capsys.readouterr().out


def report_metadata():
    counts = training.counts([0, 0, 1, 1], [False, True, False, True])
    return dict(review_date='2026-11-27', selected=counts, selected_at_50=counts,
                logistic_candidate={'tp': 1, 'fp': 1, 'fn': 1}, constrained_vs_unconstrained=None,
                cutoff=.55, false_flag_budget=1, experiment_max_difference=None,
                constraint={'terms': 48, 'single_input_terms': True, 'passed': True,
                            'monotone_terms': {'existing_debt_gbp': {'direction_changes': 0}}},
                money={'false_flag_loans': 1000, 'missed_default_loans': 2000},
                gaps={'sex': (0, -.2, .2), 'housing': (0, -.2, .2)},
                prior_reserved_evaluation_completed=False)


@pytest.mark.parametrize('completed', [False, True])
def test_generated_report_uses_completed_evaluation_marker_without_claiming_untouched_data(tmp_path, monkeypatch, completed):
    monkeypatch.setattr(training, 'ROOT', tmp_path)
    if completed:
        marker = tmp_path/'reports'/'19_final_test'/'evaluation_completed.json'
        marker.parent.mkdir(parents=True)
        marker.write_text('{}')
    assert training.completed_reserved_evaluation_recorded() is completed
    groups = pd.DataFrame({'small_group': pd.Series(dtype=bool), 'group': pd.Series(dtype=str)})
    destination = tmp_path/'new-report.md'
    training._write_report(destination, report_metadata(), groups, pd.DataFrame())
    text = destination.read_text()
    assert 'All figures are development results.' in text
    assert 'reserved test split has not been read' not in text
    assert 'Evaluate the reserved 1,200 records once' not in text
    assert '## Validation status' in text
    if completed:
        assert 'completed reserved evaluation is already recorded' in text
        assert 'This run is subsequent development' in text
        assert 'No completed reserved-evaluation marker' not in text
    else:
        assert 'No completed reserved-evaluation marker' in text
        assert 'absence does not establish' in text
