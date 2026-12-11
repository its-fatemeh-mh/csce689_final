"""Small wrapper so the pipeline can use OpenAI or Anthropic.
API keys come from the environment: OPENAI_API_KEY or ANTHROPIC_API_KEY."""
import json
import os
import re


class LLM:
    def __init__(self, provider="openai", model="gpt-4o", temperature=0.7, max_tokens=1000):
        self.provider, self.model = provider, model
        self.temperature, self.max_tokens = temperature, max_tokens
        if provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        elif provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def chat(self, messages, system=None, temperature=None, json_mode=False, schema=None):
        """messages: [{"role": "user"|"assistant", "content": str}]
        schema: optional JSON schema. With Anthropic it is enforced through structured outputs
        (output_config.format); with OpenAI, JSON mode is used and the prompt describes the shape."""
        temp = self.temperature if temperature is None else temperature
        if self.provider == "openai":
            msgs = ([{"role": "system", "content": system}] if system else []) + messages
            kw = {"response_format": {"type": "json_object"}} if json_mode else {}
            r = self.client.chat.completions.create(model=self.model, temperature=temp,
                                                    max_tokens=self.max_tokens, messages=msgs, **kw)
            return r.choices[0].message.content
        # anthropic: conversation must start with a user turn
        msgs = list(messages)
        if not msgs or msgs[0]["role"] != "user":
            msgs = [{"role": "user", "content": "(start)"}] + msgs
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=system or "", messages=msgs)
        if schema:
            kw["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        if temp is not None:
            kw["temperature"] = temp
        try:
            r = self.client.messages.create(**kw)
        except Exception as e:
            # Some models don't accept a temperature setting; retry once without it.
            if "temperature" in str(e).lower() and "temperature" in kw:
                kw.pop("temperature")
                r = self.client.messages.create(**kw)
            else:
                raise
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")

    def chat_json(self, messages, system=None, temperature=0.0, schema=None):
        return parse_json(self.chat(messages, system=system, temperature=temperature,
                                    json_mode=True, schema=schema))


def parse_json(raw):
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Model did not return JSON:\n{raw}")

