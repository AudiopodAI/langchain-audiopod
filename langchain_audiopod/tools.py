"""AudioPod tools for LangChain."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Type, Union

from audiopod import Client
from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import BaseModel, Field, SecretStr

# The voice the AudioPod CLI and quickstart use when none is given.
DEFAULT_VOICE_ID = 368

SOURCE_DESCRIPTION = (
    "Local file path, or an http(s) URL of an audio or video file "
    "(direct links, YouTube and SoundCloud work)."
)


def _source(source: str, file_param: str) -> Dict[str, str]:
    if source.startswith(("http://", "https://")):
        return {"url": source}
    return {file_param: source}


def _make_client(api_key: Optional[SecretStr]) -> Client:
    return Client(api_key=api_key.get_secret_value() if api_key else None)


class _AudioPodTool(BaseTool):
    client: Any = Field(default=None, exclude=True)
    """An ``audiopod.Client``. Built from ``api_key`` or AUDIOPOD_API_KEY when unset."""
    api_key: Optional[SecretStr] = None
    timeout: int = 1800
    """Seconds to wait for the AudioPod job to finish."""

    def _get_client(self) -> Client:
        if self.client is None:
            self.client = _make_client(self.api_key)
        return self.client


class TranscribeInput(BaseModel):
    source: str = Field(description=SOURCE_DESCRIPTION)
    language: Optional[str] = Field(
        default=None,
        description="Language code such as 'en' or 'es'. Leave empty to detect it.",
    )
    speaker_labels: bool = Field(
        default=False, description="Label who said what in the transcript."
    )


class AudioPodTranscribeTool(_AudioPodTool):
    """Turn speech in an audio or video file into text with AudioPod AudioTranscribe."""

    name: str = "audiopod_transcribe"
    description: str = (
        "Transcribe speech in an audio or video file to text with AudioPod "
        "AudioTranscribe. Input is a local file path or a URL. Returns the "
        "transcript as plain text."
    )
    args_schema: Type[BaseModel] = TranscribeInput

    def _run(
        self,
        source: str,
        language: Optional[str] = None,
        speaker_labels: bool = False,
        run_manager: Any = None,
    ) -> str:
        client = self._get_client()
        job = client.transcription.transcribe(
            **_source(source, "audio_file"),
            language=language,
            speaker_diarization=speaker_labels,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return client.transcription.get_transcript(job["id"], format="txt")


class SeparateStemsInput(BaseModel):
    source: str = Field(description=SOURCE_DESCRIPTION)
    mode: Literal["single", "two", "four", "six", "producer", "studio", "mastering"] = Field(
        default="four",
        description=(
            "'two': vocals and instrumental. 'four': vocals, drums, bass, other. "
            "'six': adds guitar and piano. 'producer' (8 stems), 'studio' (12) and "
            "'mastering' (16) split further. 'single': one stem, set `stem`."
        ),
    )
    stem: Optional[
        Literal["vocals", "drums", "bass", "guitar", "piano", "other", "instrumental"]
    ] = Field(default=None, description="The stem to extract when mode is 'single'.")


class AudioPodSeparateStemsTool(_AudioPodTool):
    """Split a song into stems such as vocals, drums and bass."""

    name: str = "audiopod_separate_stems"
    description: str = (
        "Split a song into separate stems (vocals, drums, bass, other and more) "
        "with AudioPod. Use it to remove vocals, make a karaoke track or isolate "
        "an instrument. Input is a local file path or a URL. Returns a download "
        "URL for each stem."
    )
    args_schema: Type[BaseModel] = SeparateStemsInput

    def _run(
        self,
        source: str,
        mode: str = "four",
        stem: Optional[str] = None,
        run_manager: Any = None,
    ) -> Dict[str, str]:
        job = self._get_client().stem_extraction.separate(
            **_source(source, "file"),
            mode=mode,
            stem=stem,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return job.get("download_urls") or {}


class RemoveNoiseInput(BaseModel):
    source: str = Field(description=SOURCE_DESCRIPTION)
    quality: Optional[Literal["balanced", "studio", "ultra"]] = Field(
        default=None,
        description=(
            "'balanced' is fastest, 'studio' suits podcasts and broadcast, 'ultra' "
            "keeps the most detail. Leave empty for 'studio'."
        ),
    )


class AudioPodRemoveNoiseTool(_AudioPodTool):
    """Remove background noise from a recording."""

    name: str = "audiopod_remove_noise"
    description: str = (
        "Remove background noise, hum and hiss from speech or other audio with "
        "AudioPod. Input is a local file path or a URL. Returns a download URL "
        "for the cleaned audio."
    )
    args_schema: Type[BaseModel] = RemoveNoiseInput

    def _run(
        self, source: str, quality: Optional[str] = None, run_manager: Any = None
    ) -> Dict[str, str]:
        job = self._get_client().denoiser.denoise(
            **_source(source, "file"),
            mode=quality,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return {"audio_url": job["output_url"]}


class SeparateSpeakersInput(BaseModel):
    source: str = Field(description=SOURCE_DESCRIPTION)
    num_speakers: Optional[int] = Field(
        default=None,
        description="How many people speak, if known. Leave empty to detect it.",
    )


class AudioPodSeparateSpeakersTool(_AudioPodTool):
    """Split a recording into one audio file per speaker."""

    name: str = "audiopod_separate_speakers"
    description: str = (
        "Split a conversation, interview or podcast into one audio file per "
        "speaker with AudioPod. Input is a local file path or a URL. Returns a "
        "download URL for each speaker."
    )
    args_schema: Type[BaseModel] = SeparateSpeakersInput

    def _run(
        self,
        source: str,
        num_speakers: Optional[int] = None,
        run_manager: Any = None,
    ) -> Dict[str, str]:
        job = self._get_client().speaker.extract(
            **_source(source, "audio_file"),
            num_speakers=num_speakers,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return {s["label"]: s["download_url"] for s in job["result"]["speakers"]}


class TextToSpeechInput(BaseModel):
    text: str = Field(description="The text to read aloud.")
    voice_id: Union[int, str] = Field(
        default=DEFAULT_VOICE_ID,
        description="AudioPod voice id. Keep the default unless the user names a voice id.",
    )
    language: Optional[str] = Field(
        default="en", description="Language code of the text, such as 'en' or 'fr'."
    )
    speed: float = Field(default=1.0, description="Speaking speed from 0.25 to 4.0.")


class AudioPodTextToSpeechTool(_AudioPodTool):
    """Read text aloud with an AudioPod voice."""

    name: str = "audiopod_text_to_speech"
    description: str = (
        "Turn text into natural speech with an AudioPod voice. Returns a download "
        "URL for the MP3."
    )
    args_schema: Type[BaseModel] = TextToSpeechInput

    def _run(
        self,
        text: str,
        voice_id: Union[int, str] = DEFAULT_VOICE_ID,
        language: Optional[str] = "en",
        speed: float = 1.0,
        run_manager: Any = None,
    ) -> Dict[str, str]:
        job = self._get_client().voice.generate_speech(
            voice_id=voice_id,
            text=text,
            language=language,
            speed=speed,
            wait_for_completion=True,
            timeout=self.timeout,
        )
        return {"audio_url": job["output_url"]}


class AudioPodToolkit(BaseToolkit):
    """All AudioPod tools, sharing one client.

    Example:
        .. code-block:: python

            from langchain_audiopod import AudioPodToolkit

            tools = AudioPodToolkit().get_tools()  # reads AUDIOPOD_API_KEY
    """

    client: Any = Field(default=None, exclude=True)
    api_key: Optional[SecretStr] = None
    timeout: int = 1800

    def get_tools(self) -> List[BaseTool]:
        client = self.client or _make_client(self.api_key)
        return [
            cls(client=client, timeout=self.timeout)
            for cls in (
                AudioPodTranscribeTool,
                AudioPodSeparateStemsTool,
                AudioPodRemoveNoiseTool,
                AudioPodSeparateSpeakersTool,
                AudioPodTextToSpeechTool,
            )
        ]
