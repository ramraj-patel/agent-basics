"""Stage 0 — bare call: send one prompt to the model and print the reply."""

import sys

from litellm import completion

from config import MODEL


def main() -> None:
    """Send the CLI prompt to the model in a single call and print the reply."""
    if len(sys.argv) < 2:
        print('usage: python main.py "your prompt"', file=sys.stderr)
        raise SystemExit(1)

    prompt = sys.argv[1]
    response = completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
