# EchoSense Edge Severity Rules

The authoritative implementation is `detection/severity.py`. Severity describes
observable evidence in an unverified possible-aggression alert. It does not
confirm bullying, intent, guilt, immediate danger, or speaker identity.

| Severity | Required evidence | Supporting evidence | Suppression and exclusion rules | Example cases |
|---|---|---|---|---|
| `LOW` | A low-risk or uncategorized monitored term with no stronger contextual evidence | Limited text evidence | Narrow harmless-object rules may remove ambiguous terms before severity calculation. Laughter or excitement may suppress remaining limited evidence. | A configured low-risk term without a direct-target pattern |
| `MEDIUM` | A configured direct-harassment term, or a low-risk term with a direct-target pattern or aggressive acoustic support | Duration of at least 4 seconds may also set a MEDIUM floor | Narrow harmless-context rules still apply before calculation. Laughter may suppress MEDIUM evidence when no HIGH term is present. | A direct insult pattern; an audio-supported low-risk monitored term |
| `HIGH` | A self-harm directive, threat-like phrase, severe direct-harassment term, repeated MEDIUM evidence, or duration of at least 7 seconds | Laughter/excitement, direct-target patterns, repetition, and acoustic evidence remain recorded as context | Laughter, `haha`, `hehe`, excitement markers, or acoustic laughter cannot cancel HIGH text evidence. A transcript-quality rejection or narrow harmless-context exclusion still prevents unsupported evidence from reaching the calculator. | `kill yourself`; a configured threat-like phrase; repeated direct harassment |

## Explainability

Each decision exposes:

- `level`
- `reasons`
- matched `term_categories`
- `supporting_evidence`

Alert logs emit these fields without printing the complete transcript. Exact
transcript text remains unchanged in the existing transcript and alert fields.
Dictionary `match_type` continues to mean word/phrase shape. Separate internal
provenance records whether evidence was original ASR text, a trusted spelling
alias, an explicit curated mishearing, or a fuzzy/unsupported correction.

## How it was said (detection/context_adjust.py)

After the word rules, an alert a word already opened can move one level:

- Loudness (A6, `ECHOSENSE_LOUDNESS_SEVERITY`): speech clearly above the room
  noise floor and louder than usual speech raises an insult one level ("said
  loudly"); speech barely above the floor and much softer than usual lowers it
  one level, never below LOW ("said softly"). Normal voice: no change.
- Playful vs real (A5, `ECHOSENSE_PLAYFUL_DISTRESS`): only Claude's banter label
  lowers (existing rule). Laughter alone never lowers (aimed insult + laughter
  stays MEDIUM, "mocking with laughter"); it adds "laughter heard — check if
  game or mocking".
  The victim saying stop/ayaw/tama na/hunong/undang/tigil na/stop it, crying,
  or another aimed insult in the same incident raises one level. Distress
  wins over playful.
- Loudness and playful/distress together move an alert at most one level from
  its word-based level; the existing distress bump counts as that level.

Threats, self-harm and extortion stay HIGH; slurs keep their own rules;
uncertain/review matches and phrases held as not aimed are not changed.

## Action needed (detection/action_needed.py)

A finalized alert gets `action_needed` with a short reason when it holds
threat, self-harm or extortion words ("threat", "self-harm", "extortion"), a
HIGH slur ("slur aimed or repeated"), or it is the 2nd+ HIGH alert from this
box within `ECHOSENSE_ACTION_REPEAT_WINDOW_MIN` minutes ("repeated HIGH x3 in
10 min"). It never changes whether an alert is sent or its level, and
needs_review alerts never get it. It travels as `action_needed:true` and
`action_needed_reason:<reason>` in `severity_evidence.supporting_evidence`;
top-level `action_needed` (bool) and `action_needed_reason` (string <= 200)
are sent only with `ECHOSENSE_ALERT_ACTION_NEEDED_FIELD=true`, once the
backend accepts them.

## Compatibility

The edge uses `LOW`, `MEDIUM`, and `HIGH` internally. The current production API
uses lowercase values, so `sender/http_client.py` converts severity to lowercase
only while building the outgoing payload. No other layer should convert labels.

## Known limitations

- Severity does not establish intent or confirm bullying.
- The system does not identify speakers, a bully, or a victim.
- Text and acoustic evidence can be affected by transcription and classification
  errors.
- Laughter may coexist with serious language; it is retained as context rather
  than treated as proof that the phrase was harmless.
- Controlled rules cannot cover every classroom expression or language variant.
- A first fuzzy-only correction cannot open an incident. The short ambiguous
  term `iyot` must be exact ASR text and needs targeting, repetition, or
  time-linked aggressive acoustic evidence before delivery.
- Human review is required for every alert.
