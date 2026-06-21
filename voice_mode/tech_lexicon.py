"""Shared tech-slang pronunciation lexicon for the auto-respeller.

This is the "common tech slang dict" that covers the cases the structural
heuristics in ``pronounce.auto_respell`` *can't* — chiefly **lowercase**
jargon. The structural pass safely spells out only UPPERCASE consonant
clusters (``AWS`` -> ``A W S``), because applying that rule to lowercase would
mangle ordinary words (``by`` -> ``B Y``). Lowercase jargon like ``aws`` or
``nginx`` therefore has to be named explicitly, and that's what lives here.

Each entry maps a token (matched case-insensitively, whole-word) to a plain
ASCII respelling that the grapheme-trained TTS engines (F5-TTS, VoxCPM2) read
correctly. The respelling is *not* IPA — these engines have no phoneme input
(see pronounce.py) — it's just English letters arranged to sound right when
read aloud.

Keep this list to the high-confidence 90% cases. It is meant to be shared and
grown by PR, not hand-maintained per user. Two rules of thumb:

  * Only add a term if the default rendering is actually *wrong*. If the engine
    already says it acceptably, leave it out — every entry is a chance for a
    false positive on a homograph.
  * Prefer respellings that are robust to the long-i / soft-vowel ambiguity of
    a grapheme model (e.g. ``koober`` not ``kuber``).
"""

# token -> spoken respelling. Keys MUST be lowercase (lookup lowercases input).
TECH_LEXICON = {
    # Cloud / infra
    "aws": "A W S",
    "gcp": "G C P",
    "k8s": "kubernetes",
    "kubectl": "koob cuttle",
    "nginx": "engine X",
    "cdn": "C D N",
    "vpc": "V P C",
    "iam": "I A M",
    "s3": "S 3",
    "ec2": "E C 2",

    # Databases
    "sql": "sequel",
    "psql": "P sequel",
    "postgres": "post gress",
    "postgresql": "post gress sequel",
    "nosql": "no sequel",
    "redis": "red iss",
    "sqlite": "sequel lite",

    # Languages / runtimes / tools
    "nodejs": "node J S",
    "npm": "N P M",
    "pnpm": "P N P M",
    "golang": "go lang",
    "pypi": "pie P I",
    "tmux": "tee mux",
    "vim": "vim",
    "regex": "reg ex",
    "cron": "cron",
    "grep": "grep",
    "json": "jason",
    "yaml": "yammel",
    "toml": "tommel",

    # Auth / web / protocols
    "jwt": "jot",
    "oauth": "oh auth",
    "cors": "cores",
    "csrf": "C S R F",
    "wsgi": "wiz ghee",
    "asgi": "az ghee",
    "guid": "goo id",
    "uuid": "U U I D",
    "gui": "gooey",
    "cli": "C L I",
    "ascii": "ask ee",
    "wysiwyg": "wizzy wig",
    "sudo": "soo doo",
    "scsi": "scuzzy",
}
