"""Build the shared side prefix from an answered parent, without the next question."""

import json
from pathlib import Path


def preparation(parent, answer, target_instructions):
    if not parent["model"].endswith("-gpu") or not answer.strip():
        raise ValueError("Expected an answered GPU parent")
    template = json.loads(
        (Path(__file__).resolve().parents[2] / "side_items.json").read_text()
    )
    side = [
        dict(role=msg["role"], content=msg["content"][0]["text"]) for msg in template
    ]
    # Qcodex surrounds the side text with markers without intervening newlines.
    side[0]["content"] = (
        side[0]["content"]
        .replace("<side_conversation>\n", "<side_conversation>")
        .replace("\n</side_conversation>", "</side_conversation>")
    )
    side.append(
        dict(
            role="developer",
            content=(
                "<model_switch>\nThe user was previously using a different model. Please continue the conversation according to the following instructions:\n\n"
                + target_instructions
                + "\n</model_switch>"
            ),
        )
    )
    return dict(
        parent,
        max_tokens=1,
        messages=parent["messages"]
        + [
            dict(role="assistant", content=answer),
            *side,
            dict(role="user", content="Prepare"),
        ],
    )


def terminal_profile(instructions):
    """Synthetic input for extracting the terminal's common CPU side instructions."""
    profile = preparation(
        dict(model="qwen4-llm-49-gpu", messages=[dict(role="user", content="start")]),
        "READY",
        instructions,
    )
    profile["chat_template_kwargs"] = dict(
        enable_thinking=False, reasoning_effort="off", preserve_thinking=True
    )
    return profile


if __name__ == "__main__":
    import qcodex

    models = qcodex.catalog_payload(qcodex.load_registry()["models"])["models"]
    print(json.dumps(terminal_profile(models[0]["base_instructions"])))
