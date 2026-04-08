"""Tests for experiment_2.unpack_battery."""

import json
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from experiment_2.unpack_battery import (
    _extract_trialdata,
    _parse_subject_data,
    _save_subject_csv,
    unpack_battery,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_subject_data_string(
    prolific_id='test_participant_001',
    date_time=1234567890,
    trialdata=None,
):
    """Build a Python-dict-literal string that mirrors real battery exports."""
    if trialdata is None:
        trialdata = [
            {'trial_type': 'fullscreen', 'trial_index': 0, 'rt': 500},
            {'trial_type': 'test', 'trial_index': 1, 'rt': 600},
        ]
    # trialdata is stored as a JSON string inside the Python dict
    td_json = json.dumps(trialdata)
    return repr({
        'uniqueid': '0',
        'current_trial': 0,
        'dateTime': date_time,
        'trialdata': td_json,
        'status': 3,
        'prolific_id': prolific_id,
    })


def _make_battery_json(tmp_path, experiments=None):
    """Write a minimal battery JSON and return its path."""
    if experiments is None:
        experiments = {
            'stop_signal_with_integrated_memory': [
                {
                    'subject': 'abc123',
                    'data': _make_subject_data_string(
                        prolific_id='pid_001',
                        date_time=9999,
                    ),
                },
                {
                    'subject': 'def456',
                    'data': _make_subject_data_string(
                        prolific_id='pid_002',
                        date_time=8888,
                    ),
                },
            ],
            'race_ethnicity_RMR_survey_rdoc': [
                {
                    'subject': 'abc123',
                    'data': _make_subject_data_string(
                        prolific_id='pid_001',
                        date_time=7777,
                    ),
                },
            ],
        }
    json_path = tmp_path / 'test_battery.json'
    json_path.write_text(json.dumps(experiments))
    return json_path


# ---------------------------------------------------------------------------
# _parse_subject_data
# ---------------------------------------------------------------------------

class TestParseSubjectData:
    def test_basic_parsing(self):
        raw = _make_subject_data_string(prolific_id='p123', date_time=42)
        result = _parse_subject_data(raw)
        assert isinstance(result, dict)
        assert result['prolific_id'] == 'p123'
        assert result['dateTime'] == 42

    def test_invalid_string_raises(self):
        with pytest.raises(ValueError, match='Could not parse'):
            _parse_subject_data('{not valid python}')

    def test_empty_string_raises(self):
        with pytest.raises(ValueError):
            _parse_subject_data('')


# ---------------------------------------------------------------------------
# _extract_trialdata
# ---------------------------------------------------------------------------

class TestExtractTrialdata:
    def test_json_string_trialdata(self):
        trials = [{'a': 1}, {'a': 2}]
        subject_dict = {'trialdata': json.dumps(trials)}
        df = _extract_trialdata(subject_dict)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2
        assert list(df.columns) == ['a']

    def test_list_trialdata(self):
        trials = [{'x': 10}]
        subject_dict = {'trialdata': trials}
        df = _extract_trialdata(subject_dict)
        assert len(df) == 1

    def test_missing_trialdata_returns_none(self):
        assert _extract_trialdata({}) is None

    def test_empty_list_returns_none(self):
        assert _extract_trialdata({'trialdata': '[]'}) is None

    def test_none_trialdata_returns_none(self):
        assert _extract_trialdata({'trialdata': None}) is None


# ---------------------------------------------------------------------------
# _save_subject_csv
# ---------------------------------------------------------------------------

class TestSaveSubjectCsv:
    def test_creates_directory_and_file(self, tmp_path):
        df = pd.DataFrame({'col': [1, 2, 3]})
        out = _save_subject_csv(
            df, 'pid_test', 'my_experiment', '12345', tmp_path,
        )
        assert out.exists()
        assert out.parent.name == 'my_experiment'
        assert out.parent.parent.name == 'pid_test'
        loaded = pd.read_csv(out)
        assert len(loaded) == 3

    def test_filename_format(self, tmp_path):
        df = pd.DataFrame({'x': [0]})
        out = _save_subject_csv(df, 'abc', 'exp', '999', tmp_path)
        assert out.name == 'sub-abc_task-exp_date-999.csv'


# ---------------------------------------------------------------------------
# unpack_battery (integration)
# ---------------------------------------------------------------------------

class TestUnpackBattery:
    def test_full_unpack(self, tmp_path):
        json_path = _make_battery_json(tmp_path)
        out_dir = tmp_path / 'preprocessed'

        stats = unpack_battery(json_path, preprocessed_data_dir=out_dir)

        assert stats['experiments_processed'] == 2
        assert stats['subjects_saved'] == 3   # 2 + 1
        assert stats['subjects_skipped'] == 0
        assert len(stats['files_written']) == 3

        # Verify directory structure
        assert (out_dir / 'pid_001' / 'stop_signal_with_integrated_memory').is_dir()
        assert (out_dir / 'pid_002' / 'stop_signal_with_integrated_memory').is_dir()
        assert (out_dir / 'pid_001' / 'race_ethnicity_RMR_survey_rdoc').is_dir()

    def test_filter_experiments(self, tmp_path):
        json_path = _make_battery_json(tmp_path)
        out_dir = tmp_path / 'preprocessed'

        stats = unpack_battery(
            json_path, preprocessed_data_dir=out_dir,
            experiments=['race_ethnicity_RMR_survey_rdoc'],
        )
        assert stats['experiments_processed'] == 1
        assert stats['subjects_saved'] == 1

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            unpack_battery(tmp_path / 'nonexistent.json')

    def test_invalid_json_structure_raises(self, tmp_path):
        bad_json = tmp_path / 'bad.json'
        bad_json.write_text(json.dumps([1, 2, 3]))
        with pytest.raises(ValueError, match='Expected top-level dict'):
            unpack_battery(bad_json, preprocessed_data_dir=tmp_path / 'out')

    def test_subject_without_prolific_id_skipped(self, tmp_path):
        experiments = {
            'exp1': [{
                'subject': 'x',
                'data': repr({
                    'uniqueid': '0',
                    'current_trial': 0,
                    'dateTime': 1,
                    'trialdata': json.dumps([{'a': 1}]),
                    'status': 3,
                    # no prolific_id key
                }),
            }],
        }
        json_path = _make_battery_json(tmp_path, experiments=experiments)
        stats = unpack_battery(json_path, preprocessed_data_dir=tmp_path / 'out')
        assert stats['subjects_skipped'] == 1
        assert stats['subjects_saved'] == 0

    def test_subject_with_empty_trialdata_skipped(self, tmp_path):
        experiments = {
            'exp1': [{
                'subject': 'x',
                'data': repr({
                    'uniqueid': '0',
                    'current_trial': 0,
                    'dateTime': 1,
                    'trialdata': '[]',
                    'status': 3,
                    'prolific_id': 'pid_empty',
                }),
            }],
        }
        json_path = _make_battery_json(tmp_path, experiments=experiments)
        stats = unpack_battery(json_path, preprocessed_data_dir=tmp_path / 'out')
        assert stats['subjects_skipped'] == 1
        assert stats['subjects_saved'] == 0
