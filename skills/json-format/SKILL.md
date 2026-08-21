# JSON format

Validate and pretty-print a JSON file in the workspace so it is readable.

## When to use
The user asks to pretty-print, format, reindent, or check the validity of a
JSON file.

## Steps
1. Pretty-print with the Python standard library via `bash`:
   `python -m json.tool <path>`.
2. If that command exits non-zero, the JSON is invalid — report the parser error
   verbatim instead of guessing a fix.
3. To save the formatted output back, redirect it to a file:
   `python -m json.tool <path> <path>.pretty`, then read it back to confirm.
