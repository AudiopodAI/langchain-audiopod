from unittest.mock import MagicMock

import pytest
from audiopod.exceptions import AuthenticationError

from langchain_audiopod import (
    AudioPodRemoveNoiseTool,
    AudioPodSeparateSpeakersTool,
    AudioPodSeparateStemsTool,
    AudioPodTextToSpeechTool,
    AudioPodToolkit,
    AudioPodTranscribeTool,
)


@pytest.fixture
def client() -> MagicMock:
    return MagicMock()


def test_transcribe_from_url(client: MagicMock) -> None:
    client.transcription.transcribe.return_value = {"id": 7, "status": "COMPLETED"}
    client.transcription.get_transcript.return_value = "Hello there."

    out = AudioPodTranscribeTool(client=client).invoke(
        {"source": "https://example.com/a.mp3", "speaker_labels": True}
    )

    assert out == "Hello there."
    client.transcription.transcribe.assert_called_once_with(
        url="https://example.com/a.mp3",
        language=None,
        speaker_diarization=True,
        wait_for_completion=True,
        timeout=1800,
    )
    client.transcription.get_transcript.assert_called_once_with(7, format="txt")


def test_transcribe_from_local_file(client: MagicMock) -> None:
    client.transcription.transcribe.return_value = {"id": 1}
    client.transcription.get_transcript.return_value = "x"

    AudioPodTranscribeTool(client=client).invoke({"source": "talk.m4a", "language": "es"})

    kwargs = client.transcription.transcribe.call_args.kwargs
    assert kwargs["audio_file"] == "talk.m4a"
    assert "url" not in kwargs
    assert kwargs["language"] == "es"


def test_separate_stems(client: MagicMock) -> None:
    urls = {"vocals": "https://cdn/v.wav", "instrumental": "https://cdn/i.wav"}
    client.stem_extraction.separate.return_value = {"id": 3, "download_urls": urls}

    out = AudioPodSeparateStemsTool(client=client).invoke({"source": "song.mp3", "mode": "two"})

    assert out == urls
    client.stem_extraction.separate.assert_called_once_with(
        file="song.mp3", mode="two", stem=None, wait_for_completion=True, timeout=1800
    )


def test_separate_stems_rejects_unknown_mode(client: MagicMock) -> None:
    with pytest.raises(Exception):
        AudioPodSeparateStemsTool(client=client).invoke({"source": "a.mp3", "mode": "nine"})
    client.stem_extraction.separate.assert_not_called()


def test_remove_noise(client: MagicMock) -> None:
    client.denoiser.denoise.return_value = {"output_url": "https://cdn/clean.wav"}

    out = AudioPodRemoveNoiseTool(client=client).invoke(
        {"source": "http://example.com/noisy.wav", "quality": "ultra"}
    )

    assert out == {"audio_url": "https://cdn/clean.wav"}
    client.denoiser.denoise.assert_called_once_with(
        url="http://example.com/noisy.wav", mode="ultra", wait_for_completion=True, timeout=1800
    )


def test_separate_speakers(client: MagicMock) -> None:
    client.speaker.extract.return_value = {
        "result": {
            "speakers": [
                {"label": "SPEAKER_00", "download_url": "https://cdn/0.wav", "audio_path": "x"},
                {"label": "SPEAKER_01", "download_url": "https://cdn/1.wav", "audio_path": "y"},
            ]
        }
    }

    out = AudioPodSeparateSpeakersTool(client=client).invoke(
        {"source": "interview.mp3", "num_speakers": 2}
    )

    assert out == {"SPEAKER_00": "https://cdn/0.wav", "SPEAKER_01": "https://cdn/1.wav"}
    client.speaker.extract.assert_called_once_with(
        audio_file="interview.mp3", num_speakers=2, wait_for_completion=True, timeout=1800
    )


def test_text_to_speech_default_voice(client: MagicMock) -> None:
    client.voice.generate_speech.return_value = {"output_url": "https://cdn/s.mp3"}

    out = AudioPodTextToSpeechTool(client=client).invoke({"text": "Hi."})

    assert out == {"audio_url": "https://cdn/s.mp3"}
    client.voice.generate_speech.assert_called_once_with(
        voice_id=368, text="Hi.", language="en", speed=1.0, wait_for_completion=True, timeout=1800
    )


def test_job_failure_propagates(client: MagicMock) -> None:
    client.denoiser.denoise.side_effect = Exception("Denoising failed: bad audio")
    with pytest.raises(Exception, match="bad audio"):
        AudioPodRemoveNoiseTool(client=client).invoke({"source": "a.wav"})


def test_toolkit_shares_one_client(client: MagicMock) -> None:
    tools = AudioPodToolkit(client=client, timeout=60).get_tools()

    assert [t.name for t in tools] == [
        "audiopod_transcribe",
        "audiopod_separate_stems",
        "audiopod_remove_noise",
        "audiopod_separate_speakers",
        "audiopod_text_to_speech",
    ]
    assert all(t.client is client and t.timeout == 60 for t in tools)


def test_tool_schemas_are_described() -> None:
    for tool in AudioPodToolkit(client=MagicMock()).get_tools():
        assert tool.description
        for name, prop in tool.args.items():
            assert prop.get("description"), f"{tool.name}.{name} has no description"


def test_client_built_from_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUDIOPOD_API_KEY", raising=False)
    tools = AudioPodToolkit(api_key="ap_test_key").get_tools()
    assert tools[0].client.api_key == "ap_test_key"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUDIOPOD_API_KEY", raising=False)
    with pytest.raises(AuthenticationError):
        AudioPodToolkit().get_tools()
