from supportpilot import config


def test_repo_root_is_the_project_folder() -> None:
    assert (config.REPO_ROOT / "pyproject.toml").is_file()


def test_tracked_helpcentre_files_exist() -> None:
    assert config.OUTLINE_PATH.is_file()
    assert config.BANK_FACTS_PATH.is_file()


def test_teacher_settings_fit_an_article_prompt() -> None:
    assert config.TEACHER.max_model_len >= 8192
    assert 0 < config.TEACHER.gpu_memory_utilization < 1
