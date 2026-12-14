"""
Shared OpenAI JSON call used by s2_normalize (entity normalization) and
s6_link_judge (link verification).

Model: config.OPENAI_MODEL (env OPENAI_MODEL overrides it).
GPT-5-family / reasoning models reject a custom temperature, so we first ask
for temperature=0 and, if the model refuses that parameter, drop it for the rest
of the run. Set OPENAI_REASONING_EFFORT (e.g. "minimal" / "low") to pass a
reasoning effort; reasoning tokens are billed as output, so lower is cheaper.

Check that the model name works and see per-call token usage before a full run:
    python -m revision.kg_pipeline.llm
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revision import config as C  # noqa: E402

_state = {"temperature_ok": True}


def chat_json(client, prompt, model=None):
    """Returns (parsed_json, usage) where usage = (input, output, reasoning) tokens."""
    import openai

    kwargs = {"model": model or C.OPENAI_MODEL, "response_format": {"type": "json_object"},
              "messages": [{"role": "user", "content": prompt}]}
    if os.environ.get("OPENAI_REASONING_EFFORT"):
        kwargs["reasoning_effort"] = os.environ["OPENAI_REASONING_EFFORT"]
    if _state["temperature_ok"]:
        try:
            resp = client.chat.completions.create(temperature=0, **kwargs)
        except openai.BadRequestError as e:
            if "temperature" not in str(e).lower():
                raise
            _state["temperature_ok"] = False  # model only supports its default temperature
            resp = client.chat.completions.create(**kwargs)
    else:
        resp = client.chat.completions.create(**kwargs)
    u = resp.usage
    details = getattr(u, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", 0) or 0
    return json.loads(resp.choices[0].message.content), (u.prompt_tokens, u.completion_tokens, reasoning)


def temperature_used():
    return 0 if _state["temperature_ok"] else "model default"


if __name__ == "__main__":
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: add it to the .env file in the repo root (see .env.example)")
    from revision.kg_pipeline.s2_normalize import PROMPT

    names = ["jokowi", "pkb", "korea selatan", "pertama", "##f", "timur tengah"]
    result, (inp, out, reas) = chat_json(OpenAI(), PROMPT.format(entities=json.dumps(names)))
    print(f"model={C.OPENAI_MODEL} temperature={temperature_used()} "
          f"reasoning_effort={os.environ.get('OPENAI_REASONING_EFFORT', 'model default')}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"tokens: input={inp} output={out} (of which reasoning={reas}) for {len(names)} mentions")
    print("A full run sends ~1,300-1,900 batches of 80 mentions; scale output tokens accordingly.")
