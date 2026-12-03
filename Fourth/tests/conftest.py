import pytest


@pytest.fixture
def wait_on_speaker_review(monkeypatch):
    """Reserve scripted replies for the original decodes in delivery/failure tests."""
    from fourth_asr.http_service import HTTPStreamSession
    from fourth_asr.protocol import WAIT

    monkeypatch.setattr(HTTPStreamSession, "review_speaker_audio", lambda self, history, audio: WAIT)
