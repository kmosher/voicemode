"""Tests for the deterministic dejargonizer and built-in homograph rules."""

import pytest

from voice_mode.pronounce import auto_respell, PronounceManager


@pytest.mark.parametrize("text,expected", [
    # Uppercase initialisms: vowelless spelled automatically...
    ("AWS is down", "A W S is down"),
    ("DNS resolution", "D N S resolution"),
    ("an SSH key", "an S S H key"),
    # ...vowel-containing only when known.
    ("the API returned", "the A P I returned"),
    ("set the ID field", "set the I D field"),
    # Lowercase jargon — lexicon only.
    ("check the aws logs", "check the A W S logs"),
    ("restart nginx", "restart engine X"),
    ("connect to postgres", "connect to post gress"),
    ("query the SQL db", "query the sequel db"),
    # Acronyms whose letter-spelling would be wrong.
    ("parse the JSON", "parse the jason"),
    # Glued digit-keys resolve as a whole before splitting.
    ("k8s node", "kubernetes node"),
    ("fetch from S3", "fetch from S 3"),
    # Compound identifiers.
    ("getUserById failed", "get User By Id failed"),
    ("text_to_speech module", "text to speech module"),
])
def test_respells_jargon(text, expected):
    assert auto_respell(text) == expected


@pytest.mark.parametrize("text", [
    # Homograph the dejargonizer must NOT touch (handled by the built-in rule).
    "I live nearby but moved",
    # Pronounceable acronyms and all-caps emphasis stay as words.
    "NASA launched the rocket",
    "the REST endpoint",
    "it is OK",
    "YES it passed",
    "DONE building",
    # Ordinary prose, including vowelless short words.
    "a lively dog",
    "livestream now",
    "we deliver value",
    "by the way",
    "my code",
    "the cat sat",
])
def test_leaves_prose_untouched(text):
    assert auto_respell(text) == text


def test_builtin_live_rule_respells_adjective():
    mgr = PronounceManager()
    # Built-in homograph rule fires inside the full TTS pipeline.
    assert mgr.process_tts("the dashboard is live now") == "the dashboard is lyve now"


def test_pipeline_combines_rules_and_respell():
    mgr = PronounceManager()
    out = mgr.process_tts("deploy aws live, restart nginx")
    assert out == "deploy A W S lyve, restart engine X"
