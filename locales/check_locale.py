"""
Check a ChatRF locale file against English.

    python locales/check_locale.py de

Reports keys that still need translating, keys that no longer exist in English,
placeholders ({name}) that differ from the English text, and lists with the
wrong length (hours, months). Exit code is 0 when the language is complete.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import i18n  # noqa: E402


def flatten(node, prefix=""):
    if isinstance(node, dict):
        if "other" in node and all(isinstance(v, str) for v in node.values()):
            yield prefix.rstrip("."), node  # plural entry, treated as one value
            return
        for key, value in node.items():
            yield from flatten(value, f"{prefix}{key}.")
    else:
        yield prefix.rstrip("."), node


def placeholders(value):
    if isinstance(value, str):
        return set(re.findall(r"\{(\w+)\}", value))
    if isinstance(value, dict):
        found = set()
        for v in value.values():
            found |= placeholders(v)
        return found
    return set()


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    language = sys.argv[1]

    files = i18n._find_locale_files(language, ROOT)
    if not files:
        print(f"No locale file found: {ROOT / (language + '.json')}")
        print("Start by copying en.json to that name and translating it.")
        return 2

    english = dict(flatten(i18n._load_language("en", ROOT)))
    target = dict(flatten(i18n._load_language(language, ROOT)))

    problems = 0
    for key, en_value in english.items():
        if key.startswith("_meta"):
            continue
        if key not in target:
            print(f"MISSING      {key}")
            problems += 1
            continue
        value = target[key]
        if placeholders(value) != placeholders(en_value):
            print(f"PLACEHOLDERS {key}: English uses {sorted(placeholders(en_value))}, "
                  f"{language} uses {sorted(placeholders(value))}")
            problems += 1
        if isinstance(en_value, list) and (not isinstance(value, list) or len(value) != len(en_value)):
            print(f"LIST LENGTH  {key}: expected {len(en_value)} items")
            problems += 1
        if isinstance(en_value, dict) and "other" in en_value and not (isinstance(value, dict) and "other" in value):
            print(f"PLURAL       {key}: needs at least an \"other\" form")
            problems += 1

    for key in target:
        if key not in english and not key.startswith("_meta"):
            print(f"UNKNOWN      {key} (not in English; typo, or a third-party key?)")

    if "_meta.name" not in target:
        print('NO NAME      add "_meta": {"name": "<your language, in your language>"}')
        problems += 1

    print()
    if problems:
        print(f"{problems} problem(s) in '{language}'. Missing keys are spoken in English until translated.")
        return 1
    print(f"'{language}' is complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
