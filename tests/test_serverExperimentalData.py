"""Tests for ServerExperimentalData dataclass and classmethods."""

import json
import pytest
from pathlib import Path

from experiment_2.serverExperimentalData import ServerExperimentalData


# ---------------------------------------------------------------------------
# Basic instantiation
# ---------------------------------------------------------------------------

def test_ServerExperimentalData_creation():
    """ServerExperimentalData can be instantiated with required fields."""
    sed = ServerExperimentalData(
        subject='sub-001',
        battery_id=1,
        study_collection_id=134,
        fname='results_export/test.json',
        exp_name='stop_signal_with_integrated_memory',
    )
    assert sed.subject == 'sub-001'
    assert sed.battery_id == 1
    assert sed.study_collection_id == 134
    assert sed.exp_name == 'stop_signal_with_integrated_memory'


def test_ServerExperimentalData_defaults():
    """Optional fields should default to None."""
    sed = ServerExperimentalData(
        subject='sub-002',
        battery_id=1,
        study_collection_id=134,
        fname='test.json',
        exp_name='test_exp',
    )
    assert sed.date_time is None
    assert sed.prolific_id is None
    assert sed.trialdata is None


# ---------------------------------------------------------------------------
# from_json_file (#12)
# ---------------------------------------------------------------------------

class TestFromJsonFile:
    """Tests for ServerExperimentalData.from_json_file filename parsing."""

    @pytest.fixture
    def sample_json_file(self, tmp_path):
        """Create a sample JSON file with the expected filename format."""
        filename = (
            "sub-abc123_battery-1_order-0_task-stop_signal_with_integrated_memory"
            "_asgn-0_data.json"
        )
        data = {
            'dateTime': '1711234567890',
            'prolific_id': 'abc123',
            'trialdata': [
                {'trial_index': 0, 'rt': 500, 'response': 'x'},
                {'trial_index': 1, 'rt': 600, 'response': 'z'},
            ],
        }
        json_path = tmp_path / filename
        json_path.write_text(json.dumps(data))
        return json_path

    def test_parses_exp_name_from_filename(self, sample_json_file):
        """Should extract experiment name between 'task-' and '_asgn-'."""
        sed = ServerExperimentalData.from_json_file(sample_json_file)
        assert sed.exp_name == 'stop_signal_with_integrated_memory'

    def test_parses_battery_id_from_filename(self, sample_json_file):
        """Should extract battery_id from 'battery-N' in filename."""
        sed = ServerExperimentalData.from_json_file(sample_json_file)
        assert sed.battery_id == 1

    def test_extracts_prolific_id_from_json(self, sample_json_file):
        """Should read prolific_id from JSON data."""
        sed = ServerExperimentalData.from_json_file(sample_json_file)
        assert sed.prolific_id == 'abc123'

    def test_extracts_datetime_from_json(self, sample_json_file):
        """Should read dateTime from JSON data."""
        sed = ServerExperimentalData.from_json_file(sample_json_file)
        assert sed.date_time == '1711234567890'

    def test_loads_trialdata_as_dataframe(self, sample_json_file):
        """Should convert trialdata list to a DataFrame."""
        sed = ServerExperimentalData.from_json_file(sample_json_file)
        assert sed.trialdata is not None
        assert len(sed.trialdata) == 2
        assert 'rt' in sed.trialdata.columns

    def test_raises_on_missing_task_in_filename(self, tmp_path):
        """Should raise ValueError if filename has no 'task-..._asgn-' pattern."""
        bad_name = "sub-abc123_battery-1_order-0_data.json"
        data = {'trialdata': []}
        bad_path = tmp_path / bad_name
        bad_path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Could not extract experiment name"):
            ServerExperimentalData.from_json_file(bad_path)

    def test_handles_empty_trialdata(self, tmp_path):
        """Should handle JSON with empty/null trialdata gracefully."""
        filename = (
            "sub-abc123_battery-1_order-0_task-stop_signal"
            "_asgn-0_data.json"
        )
        data = {
            'dateTime': '1711234567890',
            'prolific_id': 'abc123',
            'trialdata': None,
        }
        json_path = tmp_path / filename
        json_path.write_text(json.dumps(data))
        sed = ServerExperimentalData.from_json_file(json_path)
        assert sed.trialdata is None

    def test_handles_trialdata_as_json_string(self, tmp_path):
        """Should handle trialdata stored as a JSON string (double-encoded)."""
        filename = (
            "sub-abc123_battery-1_order-0_task-stop_signal"
            "_asgn-0_data.json"
        )
        trialdata_list = [{'trial_index': 0, 'rt': 500}]
        data = {
            'dateTime': '1711234567890',
            'prolific_id': 'abc123',
            'trialdata': json.dumps(trialdata_list),
        }
        json_path = tmp_path / filename
        json_path.write_text(json.dumps(data))
        sed = ServerExperimentalData.from_json_file(json_path)
        assert sed.trialdata is not None
        assert len(sed.trialdata) == 1


# ---------------------------------------------------------------------------
# get_task_type and get_output_path
# ---------------------------------------------------------------------------

class TestUtilityMethods:
    """Tests for get_task_type and get_output_path."""

    def test_get_task_type_returns_exp_name(self):
        sed = ServerExperimentalData(
            subject='sub-001', battery_id=1, study_collection_id=134,
            fname='test.json', exp_name='stop_signal_with_integrated_memory',
        )
        assert sed.get_task_type() == 'stop_signal_with_integrated_memory'

    def test_get_output_path_structure(self, tmp_path):
        """Output path should be base_dir / prolific_id / exp_name / sub-{id}_task-{task}_date-{dt}.csv."""
        sed = ServerExperimentalData(
            subject='sub-001', battery_id=1, study_collection_id=134,
            fname='test.json', exp_name='stop_signal_with_integrated_memory',
            prolific_id='abc123', date_time='1711234567890',
        )
        output = sed.get_output_path(tmp_path)
        assert output.parent.name == 'stop_signal_with_integrated_memory'
        assert output.parent.parent.name == 'abc123'
        assert output.name.startswith('sub-abc123')
        assert output.suffix == '.csv'
