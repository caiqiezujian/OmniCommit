import pytest


@pytest.fixture
def unavailable_speaker_review(monkeypatch):
    """Leave scripted backend replies available for the per-turn fallback."""
    from fourth_asr.http_service import HTTPStreamSession

    def unavailable(self, history, audio):
        raise RuntimeError("No merged speaker decode in this per-turn replay")

    monkeypatch.setattr(HTTPStreamSession, "review_speaker_audio", unavailable)
