"""Tests for ProjectConfig."""

from pathlib import Path, PosixPath

from experiment_2.config import ProjectConfig


def test_ProjectConfig_instance():
    config = ProjectConfig(data_dir=Path('/tmp/data'))
    assert config.data_dir == PosixPath('/tmp/data')
    assert config.results_dir == PosixPath('/tmp/data/results')
    assert config.preprocessed_data_dir == PosixPath('/tmp/data/preprocessed_data')
    assert config.figures_dir == PosixPath('/tmp/data/figures')


def test_ProjectConfig_derives_all_paths_from_data_dir():
    """All sub-paths should be relative to data_dir (#13)."""
    config = ProjectConfig(data_dir=Path('/tmp/custom'))
    assert config.results_dir == Path('/tmp/custom/results')
    assert config.preprocessed_data_dir == Path('/tmp/custom/preprocessed_data')
    assert config.figures_dir == Path('/tmp/custom/figures')


def test_ProjectConfig_default_data_dir(tmp_path, monkeypatch):
    """Without .env or explicit data_dir, data_dir defaults to cwd/data."""
    monkeypatch.chdir(tmp_path)
    # Clear any .env that might interfere
    monkeypatch.delenv('EXP2_DATADIR', raising=False)
    monkeypatch.delenv('EXP2_RAWDATADIR', raising=False)
    config = ProjectConfig(project_root=tmp_path)
    assert config.data_dir == tmp_path / 'data'
    assert config.raw_data_dir == tmp_path / 'raw_data'


def test_ProjectConfig_creates_directories(tmp_path):
    """__post_init__ should create data, results, preprocessed, figures dirs (#13)."""
    data_dir = tmp_path / 'new_data'
    config = ProjectConfig(data_dir=data_dir, project_root=tmp_path)
    assert data_dir.exists()
    assert config.results_dir.exists()
    assert config.preprocessed_data_dir.exists()
    assert config.figures_dir.exists()
