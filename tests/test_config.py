"""Unit tests for the settings models in app/config.py."""

import pytest
import yaml
from pydantic import ValidationError

from app.config import CONFIG_FILE, DocumentOverride, IngestSettings, Settings


def test_settings_yaml_is_valid():
    # Loads the real config/settings.yaml: a typo or a bad range fails here.
    assert Settings().ingest.documents


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError, match="main_page_charts"):
        IngestSettings.model_validate({"main_page_charts": 200})


@pytest.mark.parametrize(
    "override",
    [
        {"pages": [5, 2]},  # first > last
        {"pages": [0, 3]},  # pages start at 1
        {"pages": [1, 10], "page_label_offset": -18},  # page 1 would be labelled -17
    ],
    ids=["reversed", "zero", "negative-label"],
)
def test_bad_document_override_is_rejected(override):
    with pytest.raises(ValidationError):
        DocumentOverride.model_validate(override)


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        IngestSettings.model_validate({"chunk_tokens": 75, "chunk_overlap_tokens": 500})


def test_settings_yaml_has_no_unknown_sections():
    sections = yaml.safe_load(CONFIG_FILE.read_text())

    assert set(sections) <= set(Settings.model_fields)
