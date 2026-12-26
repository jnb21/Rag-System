"""Level 5b: send the prompt to OpenAI."""

from openai import OpenAI

MODEL = "gpt-6-luna"
MAX_OUTPUT_TOKENS = 2000  # includes the model's hidden reasoning, not just the answer


def generate(instructions, prompt, client=None):
    """Return the model's answer. The client reads OPENAI_API_KEY from the environment."""
    client = client or OpenAI()
    response = client.responses.create(
        model=MODEL,
        instructions=instructions,
        input=prompt,
        reasoning={"effort": "low"},
        max_output_tokens=MAX_OUTPUT_TOKENS,
        store=False,  # don't keep document text in OpenAI's stored responses
    )
    if not response.output_text:
        raise RuntimeError(f"OpenAI returned no answer (status: {response.status})")
    if response.status == "incomplete":
        return response.output_text + "\n\n(The answer was cut off.)"
    return response.output_text
