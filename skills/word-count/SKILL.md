# Word count

Count the words, lines, and characters in a text file in the workspace.

## When to use
The user asks how many words, lines, or characters are in a file, or wants a
size summary of a text file.

## Steps
1. Confirm the target file exists with `bash`: `ls -1`.
2. Run `wc` on the file: `wc -w -l -m <path>` (words, lines, characters).
3. Report the three counts, labelling each. Use only the numbers `wc` printed —
   do not estimate or invent counts.
