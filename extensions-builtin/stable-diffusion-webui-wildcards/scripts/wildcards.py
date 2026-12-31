import os
import re
import sys
import secrets
from modules import scripts, script_callbacks, shared

# Wildcards True Random - Forge / Forge Neo
# Names: __up__, __folder/up__, including letters, numbers, _, -, and dots.
# Every occurrence is chosen with secrets, independently of the SD seed.

_repo_dir = scripts.basedir()

# Do not let a wildcard consume parts of the next wildcard.
NAME = r"([A-Za-z0-9_.\-/]+)"
WILDCARD_RE = re.compile(r"__" + NAME + r"__")
MASKED_RE = re.compile(r"\u00a7\u00a7" + NAME + r"\u00a7\u00a7")

# Keep masks until process(), so other scripts have less chance of
# expanding the same tokens before this script does.
LOG_PREFIX = "[wildcards-true]"


def _log(message):
    print(f"{LOG_PREFIX} {message}", file=sys.stderr)


def _wildcards_dir():
    configured = getattr(shared.cmd_opts, "wildcards_dir", None)
    return os.path.realpath(os.path.expanduser(str(configured))) if configured else os.path.realpath(
        os.path.join(_repo_dir, "wildcards")
    )


def _path_for(name):
    if not name or name.startswith(("/", "\\")) or "\\" in name:
        return None
    # A slash is allowed only as a subfolder separator.
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    base = _wildcards_dir()
    path = os.path.realpath(os.path.join(base, *parts[:-1], parts[-1] + ".txt"))
    try:
        if os.path.commonpath((base, path)) != base:
            return None
    except ValueError:
        return None
    return path


def _load_lines(path):
    # Deliberately do not cache file contents: edits are visible immediately,
    # including edits where the timestamp is preserved.
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return [
                line.strip() for line in f
                if line.strip() and not line.lstrip().startswith("#")
            ]
    except (OSError, UnicodeError) as exc:
        _log(f"cannot read: {path} ({exc})")
        return None


def _mask(text):
    if not isinstance(text, str):
        return text
    return WILDCARD_RE.sub(lambda match: "\u00a7\u00a7" + match.group(1) + "\u00a7\u00a7", text)


class WildcardsTrueRandom(scripts.Script):
    def title(self):
        return "Wildcards (true random per image & per occurrence, seed-independent)"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def order(self):
        return -10000

    def before_process(self, p, *args, **kwargs):
        _log(f"wildcards directory: {_wildcards_dir()}")
        for attr in ("prompt", "negative_prompt", "hr_prompt", "hr_negative_prompt"):
            value = getattr(p, attr, None)
            if isinstance(value, str):
                setattr(p, attr, _mask(value))
        # Forge versions may populate all_prompts before or after this callback.
        # Mask both forms, to avoid another wildcard extension consuming them.
        for attr in ("all_prompts", "all_negative_prompts",
                     "all_hr_prompts", "all_hr_negative_prompts"):
            value = getattr(p, attr, None)
            if isinstance(value, list):
                setattr(p, attr, [_mask(v) for v in value])

    def _expand_one(self, value, image_index, label):
        if not isinstance(value, str):
            return value

        # Expand masked wildcards, and also bare tokens if all_prompts
        # was constructed *after* before_process().
        text = _mask(value)
        occurrence = 0

        def replace(match):
            nonlocal occurrence
            occurrence += 1
            name = match.group(1)
            path = _path_for(name)
            if path is None:
                _log(f"invalid wildcard path: {name!r}")
                return "__" + name + "__"

            lines = _load_lines(path)
            if not lines:
                _log(f"missing or empty wildcard: __{name}__ ; file={path}")
                return "__" + name + "__"

            index = secrets.randbelow(len(lines))
            _log(
                f"{label} img#{image_index + 1} occ#{occurrence}: "
                f"__{name}__ -> {index + 1}/{len(lines)} ; file={path}"
            )
            return lines[index]

        return MASKED_RE.sub(replace, text)

    def _count(self, p):
        seeds = getattr(p, "all_seeds", None)
        if seeds:
            return len(seeds)
        return max(1, int(getattr(p, "batch_size", 1) or 1)
                   * int(getattr(p, "n_iter", 1) or 1))

    def process(self, p, *args):
        count = self._count(p)
        params = getattr(p, "extra_generation_params", None)
        fields = (
            ("all_prompts", "prompt", "prompt"),
            ("all_negative_prompts", "negative_prompt", "negative prompt"),
            ("all_hr_prompts", "hr_prompt", "hr prompt"),
            ("all_hr_negative_prompts", "hr_negative_prompt", "hr negative prompt"),
        )

        for list_attr, single_attr, label in fields:
            entries = getattr(p, list_attr, None)
            if entries:
                original = list(entries)
                if len(original) == 1:
                    expanded = [self._expand_one(original[0], i, label) for i in range(count)]
                else:
                    expanded = [self._expand_one(item, i, label)
                                for i, item in enumerate(original)]
                setattr(p, list_attr, expanded)
                if expanded:
                    setattr(p, single_attr, expanded[0])
                if (isinstance(params, dict)
                        and getattr(shared.opts, "wildcards_write_infotext", True)
                        and original != expanded):
                    params["Wildcard " + label] = original[0]
            else:
                # Some Forge versions do not populate all_* lists at this stage.
                value = getattr(p, single_attr, None)
                if isinstance(value, str):
                    expanded = [self._expand_one(value, i, label) for i in range(count)]
                    setattr(p, list_attr, expanded)
                    setattr(p, single_attr, expanded[0])
                    if (isinstance(params, dict)
                            and getattr(shared.opts, "wildcards_write_infotext", True)
                            and value != expanded[0]):
                        params["Wildcard " + label] = value


def on_ui_settings():
    shared.opts.add_option(
        "wildcards_write_infotext",
        shared.OptionInfo(
            True, "Write original prompt to infotext",
            section=("wildcards", "Wildcards")
        ).info("Original prompt before wildcards")
    )


script_callbacks.on_ui_settings(on_ui_settings)
