# Eliciting How People Prepare to Self-Track: Design of an AI-Assisted Method

The micro-narrative workflow from Skeggs et al. (CHI '25, Appendix A), with a collection prompt structured after Jacobsen et al.'s chatbot (CHI '25).

1. **Data Collection.** A chatbot interviews the participant using idiographic, descriptive, explanatory and clarifying probes. It ends when the model replies `FINISHED`.
2. **Data Extraction.** The participant's own words are pulled into JSON: the experience, five decisions, and changes.
3. **Narrative Creation.** One story is written per persona (Formal, Friend), and the participant picks one.
4. **Adaptation.** The participant asks for changes until they accept the story.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit interface: the chat, the persona choice and the adaptation loop. It resumes a session from `?session=...` in the URL, and `?debug=1` adds the debug sidebar. |
| `pipeline.py` | The four steps of the workflow. The `Session` class holds a participant's state, fills the prompt templates, calls the model at each step and saves the session to `outputs/`. It also holds the extraction keys and the JSON schemas. |
| `llm.py` | A small wrapper that gives Anthropic and OpenAI the same interface. It also parses the model's JSON replies. |
| `config.yaml` | Settings: the model and provider, the prompt file paths, the personas and the turn limit. |
| `requirements.txt` | The Python packages to install. |
| `prompts/` | The prompt text for each step and persona (see [Change the prompts](#change-the-prompts)). |
| `outputs/` | Where saved sessions go. |
| `report.pdf` | The project report. |

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
streamlit run app.py
```

The app opens in your browser. Open `http://localhost:8501/?debug=1` to get a sidebar with the extraction JSON, the answers passed to the narrative prompt, every LLM call, and a restart button.

Each session is saved to `outputs/session_*.json` after every step, and its id is kept in the URL (`?session=...`). Refreshing the page or reopening that link continues the same chat; with `?debug=1`, the sidebar also lists saved sessions to resume. The file's `stage` field is `done` once the story is accepted. The file holds the transcript, the extraction, all the stories, the chosen persona, every adaptation request, the final story, and a log of every prompt and output.

## Change the prompts

All prompts are plain text files. Edit them and click Restart (or refresh the page); no code changes are needed.

| File | Stage | Placeholders filled by the code |
|---|---|---|
| `prompts/opening_message.txt` | first message, hard-coded | none |
| `prompts/collection.txt` | collection (system prompt; the chat history is sent as messages) | none |
| `prompts/extraction.txt` | extraction | `{conversation_history}` |
| `prompts/narrative.txt` | narrative, run once per persona | `{persona_prompt}`, `{answers}` |
| `prompts/personas/*.txt` | persona voices | none |
| `prompts/adaptation.txt` | adaptation | `{scenario}`, `{input}` |

- **Adding a persona:** create a text file in `prompts/personas/` and list it under `personas:` in `config.yaml`.
- **Changing the extraction keys:** if you rename or add keys, update `DECISIONS` / `SUBFIELDS` at the top of `pipeline.py`. Those lists turn the JSON into the `{answers}` list.
- **Model and provider:** the default is Claude (`provider: anthropic`, `name: claude-opus-5-5` in `config.yaml`). With Claude, the extraction and story steps use structured outputs: `EXTRACTION_SCHEMA` and `NARRATIVE_SCHEMA` in `pipeline.py` guarantee valid JSON in the expected shape. If you change the extraction keys, update the schema too.
- **Using OpenAI:** set `provider: openai` and `name: gpt-4o` in `config.yaml`, and set `OPENAI_API_KEY` instead of the Anthropic key. OpenAI uses JSON mode, so the shape comes from the prompt alone. Both papers used `gpt-4o-2024-05-13`.
