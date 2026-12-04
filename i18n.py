"""
ChatRF localization

Everything the repeater says through Piper TTS lives in editable JSON files in
the ``locales/`` folder.

The language is a single global setting in config/settings/config.ini:

    [General]
    language = el

If the setting is missing the language is Greek.

This file has no dependency on the rest of ChatRF so that the repeater, the AI
mode process and every module can import it.

Usage:

    import i18n
    text = i18n.t("weather.report", city="Serres", temp=21)

Inside a module, ``self.t(...)`` does the same thing.
"""

import configparser
import copy
import json
import logging
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

LOCALES_DIR = Path(__file__).resolve().parent / "locales"
DEFAULT_CONFIG_FILE = "config/settings/config.ini"

DEFAULT_LANGUAGE = "el"

# Language that must always exist. Any key missing from the active language falls back to it.
FALLBACK_LANGUAGE = "en"

_MISSING = object()


def _norm(code):
    """Normalize language code: 'pt-BR' -> 'pt_br'."""
    return str(code).strip().replace("-", "_").lower()


def _deep_merge(base, extra):
    """Merge ``extra`` into ``base`` (in place), nested dicts are merged."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _find_locale_files(language, locales_dir=None):
    """
    Return the files for a language: <lang>.json first, then <lang>.*.json in
    alphabetical order (so extras override the core file).
    """
    locales_dir = Path(locales_dir or LOCALES_DIR)
    wanted = _norm(language)
    core, extras = [], []
    if not locales_dir.is_dir():
        return []
    for path in sorted(locales_dir.glob("*.json")):
        stem = path.stem
        if _norm(stem) == wanted:
            core.append(path)
        elif _norm(stem.split(".", 1)[0]) == wanted and "." in stem:
            extras.append(path)
    return core + extras


def _load_language(language, locales_dir=None):
    """Load and merge all files of one language. Returns {} if none are usable."""
    data = {}
    for path in _find_locale_files(language, locales_dir):
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = json.load(f)
            if not isinstance(content, dict):
                raise ValueError("top level must be a JSON object")
            _deep_merge(data, content)
        except Exception as e:
            # A broken file must never take the repeater down
            logger.error(f"Locale file {path.name} could not be loaded and was skipped: {e}")
    return data


def available_languages(locales_dir=None):
    """Return {code: display name} for every <lang>.json in the locales folder."""
    locales_dir = Path(locales_dir or LOCALES_DIR)
    found = {}
    if not locales_dir.is_dir():
        return found
    for path in sorted(locales_dir.glob("*.json")):
        if "." in path.stem:
            continue  # extra file, not a language
        meta = _load_language(path.stem, locales_dir).get("_meta", {})
        found[path.stem] = meta.get("name", path.stem)
    return found


class Translator:
    def __init__(self, language=DEFAULT_LANGUAGE, locales_dir=None):
        self.locales_dir = locales_dir
        self.requested_language = language
        self._warned = set()

        self._fallback = _load_language(FALLBACK_LANGUAGE, locales_dir)
        if not self._fallback:
            logger.error(
                f"English locale file ({FALLBACK_LANGUAGE}.json) not found in "
                f"{locales_dir or LOCALES_DIR}; spoken text will be missing!"
            )

        if _norm(language) == FALLBACK_LANGUAGE:
            self._active = self._fallback
            self.language = FALLBACK_LANGUAGE
        else:
            self._active = _load_language(language, locales_dir)
            if self._active:
                self.language = _norm(language)
            else:
                logger.warning(
                    f"No usable locale file for language '{language}' "
                    f"(looked for {_norm(language)}.json in {locales_dir or LOCALES_DIR}); "
                    f"falling back to English"
                )
                self._active = self._fallback
                self.language = FALLBACK_LANGUAGE

    # Lookup

    @staticmethod
    def _walk(data, key):
        node = data
        for part in key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return _MISSING
        return node

    def _warn_once(self, message):
        if message not in self._warned:
            self._warned.add(message)
            logger.warning(message)

    @property
    def primary_language(self):
        """'pt_br' -> 'pt'"""
        return self.language.split("_")[0]

    def meta(self, key, default=None):
        """Read a value from the active language's ``_meta`` block."""
        value = self._walk(self._active.get("_meta", {}), key)
        return default if value is _MISSING else value

    def whisper_language(self):
        """Language code given to Whisper (defaults to the language itself)."""
        return self.meta("whisper_language", self.primary_language)

    def openweather_language(self):
        """Language code for the OpenWeather ``lang`` parameter."""
        return self.meta("openweather_lang", self.primary_language)

    def get(self, key, default=None):
        """
        Raw value for a key (string, list or dict), active language first and
        English as the fallback. Dicts are merged with English so a partly
        translated table still has an entry for every key.
        """
        active = self._walk(self._active, key)
        fallback = self._walk(self._fallback, key)

        if active is _MISSING and fallback is _MISSING:
            return default
        if active is _MISSING:
            self._warn_once(f"Locale '{self.language}' has no '{key}', using English")
            return copy.deepcopy(fallback)
        if isinstance(active, dict) and isinstance(fallback, dict) and not self._is_plural(active):
            merged = copy.deepcopy(fallback)
            _deep_merge(merged, active)
            return merged
        return active

    @staticmethod
    def _is_plural(node):
        return isinstance(node, dict) and "other" in node

    def _choose_plural(self, node, count):
        if count == 0 and "zero" in node:
            return node["zero"]
        if count == 1 and "one" in node:
            return node["one"]
        return node["other"]

    def t(self, key, default=None, **kwargs):
        """
        Localized, formatted text for ``key``.

        ``{name}`` placeholders are filled from keyword arguments. A value
        written as {"one": "...", "other": "..."} is a plural form chosen with
        the ``count`` keyword argument.

        If the key does not exist anywhere ``default`` is returned.
        """
        raw = self.get(key, _MISSING)
        if raw is _MISSING:
            self._warn_once(f"Missing locale key '{key}' (not in '{self.language}' or English)")
            raw = default if default is not None else key

        template = self._resolve_template(raw, kwargs.get("count"))
        if template is None:
            self._warn_once(f"Locale key '{key}' is not a text value")
            return default if default is not None else key

        try:
            return template.format(**kwargs)
        except (KeyError, IndexError, ValueError) as e:
            logger.error(f"Locale key '{key}' ({self.language}) could not be formatted: {e!r}")
            # Try the English text before giving up
            fb = self._walk(self._fallback, key)
            fb_template = self._resolve_template(fb, kwargs.get("count")) if fb is not _MISSING else None
            if fb_template is not None and fb_template != template:
                try:
                    return fb_template.format(**kwargs)
                except (KeyError, IndexError, ValueError):
                    pass
            return template

    def _resolve_template(self, raw, count):
        if isinstance(raw, str):
            return raw
        if self._is_plural(raw):
            if count is None:
                self._warn_once("A plural locale entry was used without count=")
                return raw["other"]
            return self._choose_plural(raw, count)
        return None

    # Shared Helpers

    def spoken_clock(self, hour, minute):
        """'three fifteen' / 'τρεις και 15' for a 24h hour and a minute."""
        hours = self.get("time.hours")
        index = hour % 12
        if isinstance(hours, list) and len(hours) == 12:
            hour_word = hours[index]
        else:
            hour_word = str(index)

        if minute == 0:
            return self.t("time.clock_exact", hour=hour_word)

        minute_word = str(minute)
        if minute < 10:
            minute_word = self.t("time.minute_under_ten", minute=minute)
        return self.t("time.clock_minutes", hour=hour_word, minute=minute_word)

    def spoken_date(self, year, month, day):
        months = self.get("time.months")
        if isinstance(months, list) and len(months) == 12:
            month_word = months[month - 1]
        else:
            month_word = str(month)
        return self.t("time.date", day=day, month=month_word, year=year)

    def spoken_time_and_date(self, now):
        """Full 'The time is ... Today is ...' announcement for a datetime."""
        return self.t(
            "time.announcement",
            time=self.spoken_clock(now.hour, now.minute),
            date=self.spoken_date(now.year, now.month, now.day),
        )

    def table(self, key):
        """A translation table (dict) such as band names; empty dict if absent."""
        value = self.get(key, {})
        return value if isinstance(value, dict) else {}

    def phonetic_alphabet(self):
        """{'A': 'alpha', ...} used to spell callsigns out loud."""
        table = self.get("phonetic", {})
        return table if isinstance(table, dict) else {}

    def phoneticize(self, text):
        """Spell the letters of ``text`` using the active phonetic alphabet."""
        text = str(text).strip()
        # Nothing to spell: empty, pure digits, or no Latin letters at all
        if not text or text.isdigit() or not re.search(r"[A-Za-z]", text):
            return text
        table = self.phonetic_alphabet()
        return " ".join(
            table.get(ch.upper(), ch) if ch.isalpha() else ch
            for ch in text.upper()
        )

    def localized_path(self, path):
        """
        Prefer a language-specific sibling of a data file.

        example: ``data/databases/fun_facts.txt`` -> ``data/databases/fun_facts.en.txt``
        """
        p = Path(path)
        for code in dict.fromkeys([self.language, self.primary_language]):
            candidate = p.with_name(f"{p.stem}.{code}{p.suffix}")
            if candidate.exists():
                return str(candidate)
        return str(path)

    def check_voice(self, model_path):
        """
        Warn when the Piper voice's language does not match the locale.
        """
        try:
            info_path = Path(str(model_path) + ".json")
            if not info_path.exists():
                return None
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            lang_info = info.get("language", {})
            voice_lang = _norm(lang_info.get("family") or lang_info.get("code", "")).split("_")[0]
            if not voice_lang:
                return None
            if voice_lang != self.primary_language:
                logger.warning(
                    f"Piper voice language '{voice_lang}' does not match the "
                    f"configured language '{self.language}'. Spoken text will "
                    f"sound wrong; set [Piper] model_path to a '{self.primary_language}' voice "
                    f"or change [General] language."
                )
                return False
            return True
        except Exception as e:
            logger.debug(f"Could not check Piper voice language: {e}")
            return None

# Module-level singleton

_translator = None
_lock = threading.Lock()


def read_language_setting(config_file=DEFAULT_CONFIG_FILE):
    """Read [General] language from config.ini (Default when absent)."""
    try:
        parser = configparser.ConfigParser()
        parser.read(config_file, encoding="utf-8")
        value = parser.get("General", "language", fallback=DEFAULT_LANGUAGE).strip()
        return value or DEFAULT_LANGUAGE
    except Exception as e:
        logger.warning(f"Could not read language from {config_file}: {e}")
        return DEFAULT_LANGUAGE


def init(language=None, config_file=DEFAULT_CONFIG_FILE, locales_dir=None):
    """(Re)create the global translator. Call once at startup."""
    global _translator
    with _lock:
        language = language or read_language_setting(config_file)
        _translator = Translator(language, locales_dir)
        name = _translator.meta("name", _translator.language)
        logger.info(f"Language: {_translator.language} ({name})")
        return _translator


def get_translator():
    """Return the global translator, creating it from config.ini on first use."""
    if _translator is None:
        init()
    return _translator


def t(key, default=None, **kwargs):
    return get_translator().t(key, default=default, **kwargs)


def get(key, default=None):
    return get_translator().get(key, default)


def table(key):
    return get_translator().table(key)
