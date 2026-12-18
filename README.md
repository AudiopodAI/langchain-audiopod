# langchain-audiopod

LangChain tools for [AudioPod](https://go2.gg/ap-gh-home), the online audio studio and API. Give your agent five audio skills:

| Tool | What it does | Returns |
|---|---|---|
| `audiopod_transcribe` | Speech to text with AudioTranscribe, optional speaker labels | Transcript text |
| `audiopod_separate_stems` | Split a song into vocals, drums, bass and more | A download URL per stem |
| `audiopod_remove_noise` | Remove background noise, hum and hiss | A download URL |
| `audiopod_separate_speakers` | One audio file per speaker | A download URL per speaker |
| `audiopod_text_to_speech` | Read text aloud with an AudioPod voice | A download URL |

Every tool that reads audio takes a local file path or a URL (direct links, YouTube and SoundCloud), waits for the job to finish and returns a short result an LLM can use.

## Install

```bash
pip install -U langchain-audiopod
```

## Set your API key

Create a key in your [AudioPod dashboard](https://go2.gg/ap-gh-keys), then:

```bash
export AUDIOPOD_API_KEY="ap_..."
```

Or pass it in code: `AudioPodToolkit(api_key="ap_...")`.

## Quick start

```python
from langchain_audiopod import AudioPodTranscribeTool, AudioPodToolkit

transcribe = AudioPodTranscribeTool()
print(transcribe.invoke({"source": "https://example.com/interview.mp3", "speaker_labels": True}))

# Or every tool at once, sharing one client
tools = AudioPodToolkit().get_tools()
```

## Use it in an agent

```python
from langchain.agents import create_agent
from langchain_audiopod import AudioPodToolkit

agent = create_agent(
    model=llm,  # any LangChain chat model that supports tool calling
    tools=AudioPodToolkit().get_tools(),
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Remove the vocals from ./song.mp3 and give me the links."}]}
)
print(result["messages"][-1].content)
```

## Options

- `timeout`: seconds to wait for a job (default 1800), on any tool or on `AudioPodToolkit`.
- `client`: pass your own `audiopod.Client` to reuse its settings.
- Text to speech uses voice `368` unless the agent passes another `voice_id`. Browse voices in the [text to speech guide](https://go2.gg/ap-lc-voices).

The tools are synchronous. LangChain runs them in a thread when your agent calls them with `ainvoke`.

## Pricing

The free plan includes 1,000 credits a month with no card. Paid plans start at $20 a month, or pay as you go from $5 with no subscription. See [pricing](https://go2.gg/ap-gh-pricing).

## Links

- [AudioPod docs](https://go2.gg/ap-gh-docs)
- [Python SDK](https://go2.gg/ap-gh-py-docs), which these tools are built on

## License

MIT
