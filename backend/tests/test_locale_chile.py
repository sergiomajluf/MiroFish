import csv
import json
import re
from pathlib import Path

import pytest

from app.services.oasis_profile_generator import OasisAgentProfile, OasisProfileGenerator
from app.services.simulation_config_generator import (
    SimulationConfigGenerator,
    get_default_schedule,
)
from app.services.zep_tools import ZepToolsService
from app.utils import locale as locale_module

LOCALES = Path(__file__).resolve().parents[2] / "locales"


@pytest.fixture(autouse=True)
def restore_locale():
    previous = getattr(locale_module._thread_local, "locale", None)
    yield
    if previous is None:
        if hasattr(locale_module._thread_local, "locale"):
            del locale_module._thread_local.locale
    else:
        locale_module.set_locale(previous)


def _flatten(value, prefix=""):
    for key, item in value.items():
        if isinstance(item, dict):
            yield from _flatten(item, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}", item


@pytest.mark.parametrize("name", ["es", "en"])
def test_translation_matches_reference_keys_and_placeholders(name):
    reference = dict(_flatten(json.loads((LOCALES / "zh.json").read_text("utf-8"))))
    target = dict(_flatten(json.loads((LOCALES / f"{name}.json").read_text("utf-8"))))

    assert target.keys() == reference.keys()
    for key, text in reference.items():
        if isinstance(text, list):
            assert len(target[key]) == len(text), key
        else:
            assert set(re.findall(r"\{\w+\}", target[key])) == set(
                re.findall(r"\{\w+\}", text)
            ), key


def test_spanish_locale_has_no_chinese_text():
    assert not re.search(r"[\u4e00-\u9fff]", (LOCALES / "es.json").read_text("utf-8"))


def _generator():
    return OasisProfileGenerator.__new__(OasisProfileGenerator)


def _saved(tmp_path):
    profile = OasisAgentProfile(
        user_id=0, user_name="ana_1", name="Ana", bio="Vecina", persona="Vive en Ñuñoa."
    )
    generator = _generator()
    generator._save_reddit_json([profile], str(tmp_path / "r.json"))
    generator._save_twitter_csv([profile], str(tmp_path / "t.csv"))
    reddit = json.loads((tmp_path / "r.json").read_text("utf-8"))[0]
    with (tmp_path / "t.csv").open(encoding="utf-8", newline="") as handle:
        twitter = next(csv.DictReader(handle))
    return reddit, twitter, profile


def test_agents_are_chilean_and_told_to_write_spanish_on_both_platforms(tmp_path):
    locale_module.set_locale("es")
    reddit, twitter, profile = _saved(tmp_path)

    assert reddit["country"] == "Chile"
    assert "español de Chile" in reddit["persona"]
    assert "español de Chile" in twitter["user_char"]
    assert "español de Chile" not in twitter["description"]
    assert profile.persona == "Vive en Ñuñoa."


def test_other_locales_keep_original_profile_behavior(tmp_path):
    locale_module.set_locale("zh")
    reddit, twitter, _ = _saved(tmp_path)

    assert reddit["country"] == "中国"
    assert reddit["persona"] == "Vive en Ñuñoa."
    assert twitter["user_char"] == "Vecina Vive en Ñuñoa."


@pytest.mark.parametrize("entity_type", ["student", "expert", "mediaoutlet", "ngo", "person"])
def test_rule_based_profiles_use_chile(entity_type):
    locale_module.set_locale("es")
    assert _generator()._generate_profile_rule_based("X", entity_type, "", {})["country"] == "Chile"


def test_schedule_and_time_prompt_follow_region():
    generator = SimulationConfigGenerator.__new__(SimulationConfigGenerator)
    prompts = []
    generator._call_llm_with_retry = lambda prompt, system: prompts.append((prompt, system)) or {}

    locale_module.set_locale("es")
    generator._generate_time_config("contexto", 20)
    prompt, system = prompts[0]
    assert "America/Santiago" in prompt and "东八区" not in prompt
    assert "español de Chile" in system
    config = generator._parse_time_config({}, 20)
    assert config.peak_hours == [20, 21, 22, 23]

    locale_module.set_locale("zh")
    generator._generate_time_config("contexto", 20)
    assert "东八区" in prompts[1][0]
    assert get_default_schedule()["peak_hours"] == [19, 20, 21, 22]


@pytest.mark.parametrize("name", ["es", "zh"])
def test_schedule_covers_each_hour_at_most_once(name):
    locale_module.set_locale(name)
    hours = [hour for block in get_default_schedule().values() for hour in block]
    assert len(hours) == len(set(hours))


def test_sentence_split_handles_spanish_without_breaking_numbers():
    text = "El plan cuesta $20.000 al mes. ¿Vale la pena? La norma es 0.1 mg/L."
    assert ZepToolsService._split_sentences(text) == [
        "El plan cuesta $20.000 al mes.",
        "¿Vale la pena?",
        "La norma es 0.1 mg/L.",
    ]
