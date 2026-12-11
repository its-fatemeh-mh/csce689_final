"""Micro-narrative pipeline (Skeggs et al., CHI '25, Appendix A), with a collection
prompt structured after Jacobsen et al. (CHI '25).

  1. Data Collection LLM   system prompt + chat history -> next question, or FINISHED
  2. Data Extraction LLM   transcript -> JSON (experience, 5 decisions, changes)
  3. Narrative Creation    one story per persona -> {"output_scenario": ...}
  4. Adaptation LLM        chosen story + participant's request -> revised story

All prompt text lives in prompts/*.txt. Placeholders in {braces} are filled here.
"""
import datetime as dt
import json
import pathlib
import uuid

import yaml

from llm import LLM

ROOT = pathlib.Path(__file__).parent
OUTPUTS = ROOT / "outputs"

DECISIONS = [  # (json key, label used in the {answers} list)
    ("goal", "Goal"),
    ("tool", "Tool or method"),
    ("recorded", "What they recorded"),
    ("measured", "How they measured it"),
    ("timing", "Timing"),
]
SUBFIELDS = [  # (json key, label); "what" is printed on the decision's own line
    ("why_how", "Why and how"),
    ("how_knew", "How they knew it was a good choice"),
    ("challenges", "Challenges"),
    ("could_help", "What could have helped"),
]


# JSON schemas used with Claude's structured outputs (ignored for OpenAI, which uses JSON mode).
# Every field is a required string: Claude limits schemas to 24 optional fields and also limits
# nullable/union fields, so unknown values come back as "" or "null". format_answers() treats
# missing, "", and "null" the same way.
_SUB_KEYS = ["what", "why_how", "how_knew", "challenges", "could_help"]


def _decision_schema():
    return {"type": "object",
            "properties": {k: {"type": "string"} for k in _SUB_KEYS},
            "required": _SUB_KEYS, "additionalProperties": False}


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "experience": {"type": "string"},
        **{k: _decision_schema() for k, _ in DECISIONS},
        "changes": {"type": "object",
                    "properties": {"what": {"type": "string"}, "why": {"type": "string"}},
                    "required": ["what", "why"], "additionalProperties": False},
    },
    "required": ["experience"] + [k for k, _ in DECISIONS] + ["changes"],
    "additionalProperties": False,
}

NARRATIVE_SCHEMA = {
    "type": "object",
    "properties": {"output_scenario": {"type": "string"}},
    "required": ["output_scenario"],
    "additionalProperties": False,
}


def load_config(path=ROOT / "config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_prompt(rel):
    return (ROOT / rel).read_text(encoding="utf-8").strip()


def fill(template, **values):
    """Replace only the named {placeholders}, so other braces in a prompt are left alone."""
    for k, v in values.items():
        template = template.replace("{" + k + "}", v if isinstance(v, str) else json.dumps(v))
    return template


def _val(x):
    return x.strip() if isinstance(x, str) and x.strip() and x.strip().lower() != "null" else None


def format_answers(ex):
    """Turn the extraction JSON into the labeled list used in the narrative prompt. Nulls are left out."""
    lines = []
    if _val(ex.get("experience")):
        lines.append(f"Experience: {_val(ex['experience'])}")
    for key, label in DECISIONS:
        d = ex.get(key) or {}
        if not isinstance(d, dict):
            d = {"what": d}
        sub = [(lab, _val(d.get(k))) for k, lab in SUBFIELDS]
        sub = [(lab, v) for lab, v in sub if v]
        what = _val(d.get("what"))
        if not what and not sub:
            continue
        lines.append(f"{label}: {what or '(not stated)'}")
        lines += [f"- {lab}: {v}" for lab, v in sub]
    ch = ex.get("changes") or {}
    if isinstance(ch, dict) and (_val(ch.get("what")) or _val(ch.get("why"))):
        lines.append(f"Changes: {_val(ch.get('what')) or '(not stated)'}")
        if _val(ch.get("why")):
            lines.append(f"- Why: {_val(ch['why'])}")
    return "\n".join(lines)


class Session:
    def __init__(self, cfg=None, llm=None):
        self.cfg = cfg or load_config()
        m = self.cfg.get("model", {})
        self.llm = llm or LLM(m.get("provider", "openai"), m.get("name", "gpt-4o"),
                              m.get("temperature", 0.7), m.get("max_tokens", 1000))
        p = self.cfg["prompts"]
        self.prompts = {k: read_prompt(v) for k, v in p.items()}
        self.personas = {name: read_prompt(path) for name, path in self.cfg["personas"].items()}
        self.id = uuid.uuid4().hex[:8]
        self.started = dt.datetime.now().isoformat(timespec="seconds")
        self.messages = [{"role": "assistant", "content": self.prompts["opening_message"]}]
        self.stage = "collection"        # collection -> stories -> adapting -> done
        self.extracted, self.answers = None, ""
        self.stories = {}                # persona -> story
        self.chosen_persona, self.current_story = None, ""
        self.adaptations = []            # [{"request", "before", "after"}]
        self.log = []                    # every LLM call, for checking prompts

    def _log(self, step, prompt, output):
        self.log.append({"step": step, "prompt": prompt, "output": output})

    def participant_turns(self):
        return sum(1 for m in self.messages if m["role"] == "user")

    def transcript(self):
        who = {"assistant": "AI", "user": "Human"}
        return "\n".join(f"{who[m['role']]}: {m['content']}" for m in self.messages)

    # 1. Data collection
    def user_turn(self, text):
        self.messages.append({"role": "user", "content": text})
        system = self.prompts["collection"]
        reply = self.llm.chat(self.messages, system=system).strip()
        self._log("collection", "(system prompt: prompts/collection.txt) + chat history", reply)
        finished = "FINISHED" in reply
        rest = reply.replace("FINISHED", "").strip()
        if rest:
            self.messages.append({"role": "assistant", "content": rest})
        if finished or self.participant_turns() >= self.cfg.get("max_participant_turns", 25):
            self.stage = "stories"
        self.save()
        return None if self.stage == "stories" else rest

    # 2. Data extraction
    def extract(self):
        prompt = fill(self.prompts["extraction"], conversation_history=self.transcript())
        self.extracted = self.llm.chat_json([{"role": "user", "content": prompt}], schema=EXTRACTION_SCHEMA)
        self._log("extraction", prompt, self.extracted)
        self.answers = format_answers(self.extracted)
        return self.extracted

    # 3. Narrative creation
    def build_stories(self):
        if self.extracted is None:
            self.extract()
        self.stories = {}
        for name, persona in self.personas.items():
            prompt = fill(self.prompts["narrative"], persona_prompt=persona, answers=self.answers)
            out = self.llm.chat_json([{"role": "user", "content": prompt}],
                                     temperature=self.cfg["model"].get("temperature", 0.7),
                                     schema=NARRATIVE_SCHEMA)
            self._log(f"narrative:{name}", prompt, out)
            self.stories[name] = (out.get("output_scenario") or "").strip()
        self.save()
        return self.stories

    def choose(self, persona):
        self.chosen_persona = persona
        self.current_story = self.stories[persona]
        self.stage = "adapting"
        self.save()

    # 4. Adaptation
    def adapt(self, request):
        prompt = fill(self.prompts["adaptation"], scenario=self.current_story, input=request)
        out = self.llm.chat([{"role": "user", "content": prompt}]).strip()
        self._log("adaptation", prompt, out)
        self.adaptations.append({"request": request, "before": self.current_story, "after": out})
        self.current_story = out
        self.save()
        return out

    def accept(self, final_text=None):
        if final_text is not None:
            self.current_story = final_text
        self.stage = "done"
        self.save()

    # Saving and resuming. The file is rewritten after every step, so an unfinished chat can be
    # resumed; "stage" is "done" only once the participant has accepted the story.
    def save(self, out_dir=OUTPUTS):
        out_dir = pathlib.Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"session_{self.started.replace(':', '-')}_{self.id}.json"
        record = {
            "session_id": self.id, "started": self.started, "stage": self.stage, "model": self.cfg.get("model"),
            "transcript": self.messages, "extracted": self.extracted, "answers_for_narrative": self.answers,
            "stories": self.stories, "chosen_persona": self.chosen_persona,
            "adaptations": self.adaptations, "final_story": self.current_story, "llm_calls": self.log,
        }
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, session_id, out_dir=OUTPUTS, **kw):
        """Resume a saved session by its id. Returns None if there is no file for it."""
        files = sorted(pathlib.Path(out_dir).glob(f"session_*_{session_id}.json"))
        if not files:
            return None
        r = json.loads(files[-1].read_text(encoding="utf-8"))
        s = cls(**kw)
        s.id, s.started = r["session_id"], r["started"]
        s.messages = r["transcript"]
        s.extracted, s.answers = r.get("extracted"), r.get("answers_for_narrative") or ""
        s.stories, s.chosen_persona = r.get("stories") or {}, r.get("chosen_persona")
        s.current_story, s.adaptations = r.get("final_story") or "", r.get("adaptations") or []
        s.log = r.get("llm_calls") or []
        s.stage = r.get("stage") or ("done" if s.current_story else "collection")
        return s


def list_sessions(out_dir=OUTPUTS):
    """[(session_id, stage, started, participant turns)], newest first."""
    rows = []
    for f in sorted(pathlib.Path(out_dir).glob("session_*.json"), reverse=True):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        turns = sum(1 for m in r.get("transcript", []) if m.get("role") == "user")
        rows.append((r["session_id"], r.get("stage", "done"), r.get("started", ""), turns))
    return rows
