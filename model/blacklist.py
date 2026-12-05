from typing import List

from detection.severity import (
    DESCRIPTIVE_TERMS,
    HIGH_SEVERITY_TERMS,
    LOW_SEVERITY_TERMS,
    MEDIUM_SEVERITY_TERMS,
    calculate_severity,
)
from detection.lexicon import (
    CONTEXT as LEX_CONTEXT,
    INSULT as LEX_INSULT,
    LEXICON,
    REQUEST as LEX_REQUEST,
    SELF_HARM as LEX_SELF_HARM,
    SEVERE as LEX_SEVERE,
    SWEAR as LEX_SWEAR,
    THREAT as LEX_THREAT,
)
from detection import lexicon_v5
from detection import severity as _severity
from detection import school_policy
from detection.soundalike import add_mishearings as _add_mishearings, correct_transcript
from detection.text_context import apply_harmless_context_rules
from detection.transcript_quality import phrase_ends_segment, phrase_matches
from config import SOUNDALIKE_MATCH
from model.monitored_terms import (
    build_matched_terms,
    build_term_provenance,
    get_backend_terms,
    match_backend_terms,
    normalize_text,
)

def _exact_match(term: str, text: str) -> bool:
    return phrase_matches(term, text)


def word_matches(phrase: str, text: str) -> bool:
    """Exact token/phrase match that cannot cross a strong text boundary."""
    return _exact_match(phrase, text)


def _find_hits(terms, text: str) -> List[str]:
    """Return unique dictionary entries in deterministic specificity order."""

    hits = []
    for term in sorted(
        terms,
        key=lambda item: (-len(item.split()), -len(item), item),
    ):
        if _exact_match(term, text):
            hits.append(term)
    return hits

# ══════════════════════════════════════════════════════════════
# ECHOSENSE PRODUCTION BLACKLIST
# Davao City Grade 6 Classroom Bullying Detection
# Languages: Bisaya/Cebuano + Tagalog + English + Tagbis
# Categories: Academic, Appearance/Face, Body, Emotional, Threat
# ══════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
# HARD TRIGGERS
# These alone are enough to flag — severe, unambiguous words
# ─────────────────────────────────────────────────────────────
HARD_TRIGGERS = {

    # ── Bisaya Profanity ─────────────────────────────────────
    # "iyot" is exact-match-only in soundalike.py and receives an additional
    # evidence gate in fusion because a short ASR hallucination is plausible.
    "yawa", "giatay", "bilat", "kayat", "iyot",
    "pesteng yawa", "bata og yawa", "piste", "punyeta",
    "hudas", "puta",
    # FIX 4 — removed "atay" (substring of common word "patay"/means 'liver')
    # and "buyag" (too common) — both tripped on normal speech.

    # ── Tagalog Profanity ────────────────────────────────────
    "putangina", "putang ina", "tang ina", "tangina",
    "pakyu", "anak ng puta", "anak og puta",
    "ampota", "pakshet", "hinayupak",

    # ── Threats ──────────────────────────────────────────────
    "patyon tika", "patyon ka nako", "kill you",
    "bunalan tika", "bunalan ka nako", "sumbagon tika", "patyon taka",
    "gusto kag sumbagay", "suwayi rag duol",
    "sumbagay ta", "papatayin kita",
    "papatayin kita", "mamamatay ka",

    # ── Grade 6 Bisaya (Davao) — field-observed, added ───────
    "buang",            # crazy/stupid — most-used Bisaya insult
    "buang ka",         # you are crazy
    "buang kaayo",      # very crazy
    "ulaga",            # idiot/fool in Bisaya
    "bungoan tika",     # I will punch your face (threat)
    "suntukan ta",      # let's fight (threat)
    "away ta",          # let's fight, Bisaya (promoted from SOFT_TRIGGERS)
    "sampalan tika",    # I will slap you (threat)

    # ── Severe Academic/Intelligence — Bisaya ────────────────
    "bogo", "bugok", "bulok", "way utok",
    "utok bolinaw", "utok munggos", "guba og utok",
    "sira og ulo", "kuwang og turnilyo",
    "monggi", "bogo kaayo", "bulok man ka",
    "bogo kaayo ka", "way utok ka",
    "way sulod ang utok", "bugits",

    # ── Severe Academic/Intelligence — Tagalog/English ───────
    "bobo", "tanga", "gago", "gaga", "ulol",
    "gunggong", "engot", "inutil", "luko luko",
    "retard", "sped", "monggoloid", "kupal",
    "sinto sinto",

    # ── Severe Appearance — Face Features ────────────────────
    # Bisaya face bullying
    "bungi",                    # cleft lip — very cruel
    "uling",                    # charcoal (dark skin)
    "murag uling",              # looks like charcoal
    "agta",                     # offensive dark skin comparison
    "murag ungo",               # looks like a monster
    "murag wakwak",             # looks like a witch
    "kulisap ang buhok",        # lice in hair
    "kuto",                     # lice
    "dakog ulo walay laman",    # big head nothing inside
    "nawong mo murag ungo",     # face like a monster
    "itom kaayo murag uling",   # so dark like charcoal
    "pango kaayo murag baboy",  # flat nosed like a pig
    "ngipon mo murag mais",     # teeth like corn
    "nawong mo murag piso",     # face flat like a coin
    "pangit ang nawong ug baho pa", # ugly and smelly
    "dakog ilong murag patatas", # big nose like potato
    "murag litson",             # looks like lechon (fat insult)
    "tambokikoy ka murag litson", # fat like roasted pig
    "uling ka kaayo",           # you are charcoal dark

    # Tagalog face bullying
    "negra", "negro",           # offensive skin color
    "nasunog",                  # burned (dark skin)
    "itim na itim",             # very dark
    "katulad ng uling",         # like charcoal
    "ang pangit ng mukha mo",   # your face is so ugly
    "ang itim mo parang uling", # dark like charcoal
    "mukha kang unggoy",        # face like a monkey
    "mukha kang baboy",         # face like a pig

    # ── Severe Body Shaming ───────────────────────────────────
    "tambokikoy",               # mockingly fat
    "agta",                     # dark skin comparison
    "bilatog iyak",             # vulgar anatomical insult
    "bilat sa imong iro",       # vulgar anatomical insult
    "isuka ka sa imuhang mama", # your mom regrets you
    "walay gustong makig uban sa imo", # nobody wants you

    # ── Severe Social ─────────────────────────────────────────
    "walang kwenta", "walang silbi",
    "wala kang kwenta", "hampaslupa",
    "nobody likes you", "nobody wants you",
    "you are nothing", "worthless", "go die",
    "wala kang kwenta pare",
    "mas maayo pa kung wala ka",
    "kolera", "anak og pobre",

    # ── ASR variant spellings (Whisper mishears these short Bisaya words) ──
    # Explicit aliases for hard triggers, since fuzzy matching is unsafe on
    # short words: bugo→bogo, bolok→bulok, bugog→bugok.
    "bugo", "bolok", "bugog",

    # ── English bullying sentences (Grade 6) — added ─────────
    # Both native-apostrophe and spaced ASR forms are explicit dictionary
    # entries; normalization never manufactures one form from the other.
    "you are so ugly", "you're so ugly", "you re so ugly",
    "you are stupid", "you're stupid", "you re stupid",
    "you are dumb", "you're dumb", "you re dumb",
    "you are an idiot", "you're an idiot", "you re an idiot",
    "you are fat", "you're fat", "you re fat",
    "you are ugly", "shut up",
    "nobody likes you", "no one likes you",
    "you are worthless", "you are useless",
    "go away loser", "you are a loser",
    "you are disgusting", "you smell bad",
    "you are poor", "you are dirty",
    "kill yourself", "go kill yourself",

    # ── Tagalog bullying sentences (Grade 6) — added ─────────
    "ikaw ay pangit", "pangit ka talaga",
    "ikaw ay bobo", "napaka bobo mo", "napaka tanga mo",
    "ang tanga mo", "ang bobo mo",
    "walang kwenta ka", "walang silbi ka", "hampaslupa ka",
    "walang kwenta ang buhay mo", "patay ka na sana",
    "napaka sama mo", "ikaw ay basura", "basura ka",
    "mukha kang basura", "ang dumi mo",
    "hindi ka namin kailangan", "ayaw namin sa iyo",
    "wala kang kaibigan", "walang nagmamahal sa iyo",
    "palayasin mo ang sarili mo",

    # ── Tagalog/English additions from the classroom train split ──
    "lagot ka", "lagot ka sa akin", "lagot ka sa'kin", "lagot ka sa kin",
    "bubugbugin kita", "bubugbugin ka", "bugbugin kita",
    "susuntukin kita", "susuntukin ka", "sasapakin kita",
    "suntukin kita", "suntukin ka", "sapakin kita", "sapakin ka",
    "watch out after school", "watch out after class",
    "bugbugon tika", "bugbugon taka", "bugbugon ka nako", "bugbogon tika",
    "ayaw mong masaktan", "gusto mong masaktan", "gusto mo bang masaktan",
    "gusto mong masuntok", "gusto mo bang masuntok",
    "gusto mong masampal", "gusto mo bang masampal",
    "tumahimik ka", "nakakahiya ka", "umalis ka rito", "umalis ka dito",
    "wala ka talagang kwenta", "wala kang silbi", "wala ka talagang silbi",
    "hindi ka namin kaibigan", "hindi ka namin ka-level", "hindi ka namin ka level",
    "ayaw ka naming kasama", "dukha ka", "hoy dukha",
    "dumbass", "dumbest", "waste of space", "fuck off", "shut your mouth",
    "you're useless", "you re useless", "completely useless",
    "you're pathetic", "you re pathetic",
    "everybody hates you", "everyone hates you", "nobody invited you",
    "beat you up", "i'll hurt you", "i ll hurt you", "i'll hit you", "i ll hit you",
    "you're dead", "you re dead",
    "not our friend", "we don't want you", "we don t want you",
    "you're the worst", "you re the worst",
    "looks like trash", "looks like garbage", "look like trash", "look like garbage",
    "you're embarrassing", "you re embarrassing",
    "what a loser", "what a crybaby", "what a baby",

    # ── Bisaya bullying sentences (Grade 6) — added ──────────
    "buang kaayo ka", "wala kay kapuse pahan", "wala kay pulos",
    "yawa ka gyud", "piste ka", "giatay ka", "bogo gyud ka",
    # "atay" alone is "liver" and sits inside "patay" (dead), so only the
    # directed curse is monitored.
    "atay ka", "yawa ka", "gaga ka", "bogo ka",

    # ── Bisaya (Davao) priority additions: the deployment school ──
    # Single words only where the word has no everyday meaning; otherwise
    # the directed "... ka" form ("mananap" is also just "animal").
    "amaw", "amaw ka",                  # stupid
    # "boang" (buang spelling) is covered by the sound-alike spelling fold.
    "bugo ka", "bogo ka gyud",          # stupid
    "pisti ka",                         # pest/curse (piste spelling)
    "maot ka", "maot kaayo ka",         # you're ugly
    "bati kaayo ka",                    # you're very ugly
    "luod ka",                          # you're disgusting
    "mananap ka",                       # you beast
    "bayot ka",                         # anti-gay slur, aimed
    "ulaga ka",                         # idiot
    # Vocative shouts ("Yawaa!", "Buanga!", "Animala!")
    "yawaa", "buanga", "bogoa", "animala", "amawa", "giatay ka",
    # Physical threats (tika/taka = I will ... you)
    "tadyakan tika", "tadyakan taka",   # kick you
    "sagpaon tika", "sagpaon taka",     # slap you
    "kulatahon tika",                   # beat you up
    "sumbagon taka", "sumbagon ka nako",# punch you
    "bunalan taka",                     # hit you

    # ── Grade 6 Bisaya list (school plan, 2026-11-04) ─────────
    # Body/appearance, aimed
    "niwang ka", "buktot ka", "kutohon ka", "dakog tiyan",
    "bisaya kaayo ka",                  # backward/"promdi"
    # Intelligence
    "buwang", "walay utok", "hinay ug utok", "abnoy ka", "ungo ka",
    # Poverty/family, aimed
    "pobre ka", "ilo ka",
    # Character
    "sipsip ka", "salingkapaw ka", "tikasan ka",
    # Swear words, aimed
    "gago ka", "leche ka",
    # Exclusion
    "walay ganahan nimo",
    # Threats and self-harm (always HIGH, see detection/severity.py)
    "sipaon tika", "sipaon taka", "hulata ko sa gawas", "ayaw pagsumbong",
    "magpakamatay ka",
    # Natural wordings from the school recordings
    "anak ka sa pobre", "wala ka y pulos",
    "walay pulos ka", "dili ka gusto sa tanan", "dili ka gusto",
    "wala kay bili",

    # ── Animal comparisons (very common Grade 6) — added ─────
    "murag baboy ka", "murag unggoy ka", "murag iro ka",
    "murag baka ka", "murag manok ka",
    "mukha kang baboy", "mukha kang unggoy", "mukha kang aso",
    "mukha kang hayop", "para kang hayop",
    "animal ka", "hayop ka",

    # ── Mocking / taunting phrases — added ───────────────────
    "nganong ingon ana imong nawong", "tan awa imong nawong",
    "tan awa ka sa salamin", "hala ka", "kadiyot nimo",
    "kataw anan ka", "katawa tawa ka", "kawatan ka",

    # ── Strong appearance insults — added ────────────────────
    "pangit kaayo imong nawong", "nawong mo pang kalye",
    "nawong nimo pang banyo", "nawong mo murag binuksan",
    "nawong mo murag guba", "basag ang nawong mo",

    # ── Appearance/body shaming PROMOTED from SOFT → HARD ─────
    # Direct appearance/body harassment terms represented in the monitored data.
    # (Leftover SOFT copies are filtered out by check_transcript's
    # "soft_hits not in HARD_TRIGGERS" guard, so no double-counting.)
    "tambok", "tambok ka", "tambok kaayo",
    "baboy ka", "murag baboy",
    "taba mo", "mataba ka", "ang taba mo", "ang tambok nimo",
    "fat ka", "ang fat mo",
    "dakog ilong", "dakog ilong mo",
    "pango ka", "pango kaayo", "flat nose ka",
    "pandak ka", "pandak kaayo", "putot ka",
    "itom kaayo ka", "uling kaayo ka", "negro ka", "negra ka",
    "duling ka", "bungi ka", "bungal ka",
    "baho ka", "baho mo",
    # NOTE: "pangit" is casual-common ("pangit ang panahon") — promoting it to
    # fire on a single utterance WILL cause some false alarms on normal talk.
    # Kept here per demo request.
    "pangit", "pangit ka",
}

# ─────────────────────────────────────────────────────────────
# SOFT TRIGGERS
# These need 2+ together OR repetition OR angry tone to flag
# ─────────────────────────────────────────────────────────────
SOFT_TRIGGERS = {

    # ── Mild exclamations / casual — not standalone bullying ──
    # Reclassified out of HARD_TRIGGERS: everyday expletives and playful Bisaya
    # ("away ta") that are not directed bullying on their own. Only count when
    # paired with another soft word or repeated.
    "leche", "lintik", "bwisit",

    # 'pangit' (ugly) is casual-common ("pangit ang panahon"), so it is SOFT —
    # it needs a pair or repetition to count. 'pangid' is the common Whisper
    # mishearing of 'pangit'.
    "pangit", "pangid",

    # ── Mild Academic ─────────────────────────────────────────
    "slow kaayo", "hinay og pick up", "kuwang", "abno",
    "abnormal", "pabigat", "pabigat sa grupo",
    "kuwang kuwang", "kulanging",
    "moron",
    # FIX 4 — removed "olo" (too short/common), "stupid"/"idiot"/"dumb"
    # (everyday English in songs/movies/casual talk). Also removed "bobo"/"tanga"
    # here — they are HARD triggers; listing them in both sets made a single
    # "bobo" count as hard+soft and wrongly satisfy the hard+soft rule.

    # ── Face Features — Bisaya (soft) ────────────────────────
    "dakog ilong",              # big nose
    "dakog dunggan",            # big ears
    "dakog mata",               # big eyes
    "dakog ulo",                # big head
    "pango",                    # flat nose
    "nipis ang ngabil",         # thin lips
    "baga ang ngabil",          # thick lips
    "ngipon mo murag pader",    # teeth like wall
    "ngil-ad ang ngipon",       # ugly teeth
    "gahong ang nawong",        # pockmarked face
    "puno og pimple",           # full of pimples
    "mapula ang nawong",        # blotchy red face
    "mansa ang balat",          # blotchy skin
    "baho og kilikili",         # smelly armpits
    "baho og tiil",             # smelly feet
    "baho og baba",             # bad breath
    "baho og ilong",            # smelly nose
    "lugaon ang dunggan",       # dirty waxy ears
    "bulingon",                 # dirty/unwashed
    "gididit",                  # dirty
    "kaguron",                  # covered in scabs
    "mala ang buhok",           # dirty hair
    "mata mo murag baka",       # eyes like cow
    "mata mo murag isda",       # eyes like fish
    "libat",                    # cross-eyed
    "duling",                   # cross-eyed
    "upaw",                     # bald/bad haircut
    "pisot",                    # uncircumcised (humiliating)
    "giraf",                    # long neck/awkward tall
    "ilong mo murag patatas",   # nose like potato
    "ilong mo murag saging",    # nose like banana
    "baboy ang ilong",          # pig nose
    "ulo mo murag bayong",      # head like a basket
    "ulo mo murag bola",        # head like a ball
    "piso ang nawong",          # flat face like coin
    "himbis ang nawong",        # very flat face
    "ngilit ang mata",          # squinty eyes
    "dunggan mo murag elepante", # ears like elephant
    "baho og panit",            # smelly skin
    "utal",                     # stutter
    "utal ka man",              # you stutter

    # ── Face Features — Tagalog (soft) ───────────────────────
    "malaking ilong",           # big nose
    "malaking tenga",           # big ears
    "malaking mata",            # big eyes
    "pango",                    # flat nose (same word)
    "malaking ngipin",          # big teeth
    "baho ng hininga",          # bad breath
    "malalaking ngipin",        # big teeth
    "puro pimple",              # full of pimples
    "amoy pawis",               # smells like sweat
    "amoy araw",                # smells like sun (body odor)
    "hindi naliligo",           # doesn't bathe
    "madumi",                   # dirty
    "ilong mo parang patatas",  # nose like potato
    "baboy ang ilong mo",       # pig nose
    "mata mong parang baka",    # cow eyes
    "tenga mo parang elepante", # elephant ears
    "baho ng katawan",          # smelly body
    "daming pimple",            # lots of pimples
    "pangit ang mukha",         # ugly face
    "pangit na pangit",         # very ugly

    # ── Body Shape — Bisaya (soft) ───────────────────────────
    "tambok",                   # fat
    "itom kaayo",               # very dark
    # FIX 4 — removed standalone "baboy" (casual Filipino word) and "itom"
    # (matches normal "dark" descriptions). Specific phrases below still match.
    "putot",                    # short
    "pandak",                   # short
    "niwang",                   # skinny
    "niwang kaayo",             # very skinny
    "butong",                   # all bones
    "murag palito",             # like a matchstick
    "murag sundang",            # like a machete (thin)
    "dako og tiyan",            # big belly
    "tiyan mo murag buntis",    # belly like pregnant
    "dakog bulan",              # big moon belly
    "murag dwende",             # like a dwarf
    "murag nuno",               # like a gnome
    "murag baka",               # looks like a cow
    "pangit kaayo",             # very ugly

    # ── Body Shape — Tagalog (soft) ──────────────────────────
    "mataba",                   # fat
    "payat na payat",           # very skinny
    "tumbong na buto",          # all bones
    "parang stick",             # like a stick
    "parang buntis",            # looks pregnant
    "pandak",                   # short
    "parang dwarf",             # like a dwarf
    "smelly", "stinky",         # FIX 4 — removed casual English "ugly"/"fat"

    # ── Emotional Taunting ────────────────────────────────────
    "iiyak na yan",             # about to cry
    "hilak nasad",              # crying again
    "hilak hilak",              # crybaby sounds
    "hilakon",                  # always crying
    "sgeg hilak",               # always crying
    "pikon man diay",           # sore loser
    "oa kaayo",                 # overacting
    "bida bida",                # attention seeker
    "pabida",                   # attention seeker
    "cringe kaayo ka",          # very cringe
    "jejemon",                  # social exile
    "luod kaayo ka",            # you are disgusting
    "ampon",                    # adopted (used cruelly)
    "crybaby", "loser", "freak", "weirdo",

    # ── Social Exclusion ──────────────────────────────────────
    "pikon",                    # easily offended
    "sumbong",                  # tattletale
    "sumbongera",               # female tattletale
    "sumbongero",               # male tattletale
    "isugbo sa maam",           # go tell the teacher
    "sumbong sa maam",          # tell the teacher
    "uli sa inyo oy",           # go home
    "dili ka among friend",     # not our friend
    "exclude na ta siya",       # let's exclude them
    "ayaw siya apila",          # don't include them
    "wala kang amigo",          # you have no friends
    "ikaw ang problema",        # you are the problem
    "ayaw pagpakita diri",      # don't show your face here
    "gidat ugan",               # social outcast
    "wala kay labot",           # you don't belong
    "isugbo nako ka",           # i will report you
    "sumbong didto sa imong mama", # go cry to your mom
    "loser", "get lost", "go away",
    "nobody cares", "you don't belong", "you don t belong",
    "dili ka among barkada",    # not part of our group
    # Bisaya priority additions (scolding/exclusion; context decides)
    "pahawa diri",              # get out of here
    "dili ka apil",             # you're not included
    "ayaw siya iapil",          # don't include them
    "way uwaw ka",              # shameless
    "walay uwaw ka",
    "walay ulaw ka",
    "way pulos ka",             # you're useless
    # Grade 6 Bisaya list: context decides (aimed or shouted)
    "walay kwarta", "anak sa pobre", "layo diri", "ayaw ug duol",
    "ayaw ug duol nako",        # don't come near me
    "palayo diri",              # go away from here (aimed: "palayo diri ikaw")
    # Base body/poverty words: alert only when aimed (DESCRIPTIVE_TERMS)
    "itom", "niwang", "hugaw", "buktot", "pobre", "kutohon",

    # ── Code-switch combo phrases ─────────────────────────────
    "bogo ka man gyud",         # you really are stupid
    "pangit kaayo imong nawong", # your face is very ugly
    "tambok kaayo ka",          # you are very fat
    "itom kaayo ka",            # you are very dark

    # ── Grade 6 Bisaya (Davao) — field-observed, added ───────
    "bungal",                   # missing tooth
    "bungal ka",                # you have a missing tooth
    "walay amigo",              # no friends (Bisaya)
    "wala kay amigo",           # you have no friends
    "wala kay barkada",         # you have no friends
    "walay barkada",            # no friends
    "taas kaayo ka",            # you are too tall
    "gamay kaayo ka",           # you are too small
    "pandak kaayo",             # very short
    "buto buto",                # very bony / skinny
    "kalansay",                 # skeleton — very thin
    "unano ka",                 # you are a dwarf
    "dilaw ang ngipon",         # yellow teeth
    "bulok ang ngipon",         # rotten teeth
    "wala kay ngipon",          # you have no teeth

    # ── English bullying phrases (Grade 6) — added ───────────
    # Casual English singles (ugly/stupid/dumb/idiot/...) were removed earlier as
    # false-alarm prone; re-added per request. Safe now because a lone soft word
    # only DETECTS — it cannot alert without a pair, repetition, or angry audio.
    "ugly", "so ugly", "very ugly", "you're ugly", "you re ugly",
    "stupid", "so stupid", "very stupid",
    "dumb", "so dumb", "idiot",
    "fatso", "fatty", "fat ass",
    "skinny", "too skinny", "too fat", "too tall", "too short",
    "you smell", "dirty", "so dirty",
    "big loser", "such a loser", "loser nerd",
    "cry baby", "stop crying", "you always cry",
    "nobody wants you", "no one wants you",
    "you have no friends", "friendless", "you are alone",
    "ugly face", "big nose", "flat nose", "big ears",
    "bad teeth", "yellow teeth", "bucktooth", "four eyes",
    "nerd", "geek",

    # ── Tagalog bullying phrases (Grade 6) — added ───────────
    "ang pangit mo", "napaka pangit",
    "taba mo", "mataba ka", "payat na payat",
    "pandak ka", "maitim ka",
    "amoy ka", "dami mong pimple", "pimple face",
    "malaking ilong mo", "sarat ang ilong mo", "malaking tenga mo",
    "ngipin mo", "dilaw ang ngipin mo", "baluktot ang ngipin",
    "suplado", "suplada", "epal", "arte",
    "mayabang", "hambog", "plastik", "ksp",
    "feeling maganda", "feeling gwapo", "sosyal na sosyal",
    "baduy", "jologs", "luma", "outdated",
    "bata pa", "immature", "cry baby ka", "iyakin",
    "pokpok", "siraulo", "baliw", "loka loka", "ulyanin",

    # ── Bisaya bullying phrases (Grade 6) — added ────────────
    "baho ka", "baho imong baba", "baho imong kilikili",
    "baho imong tiil", "mala imong buhok", "libog imong buhok",
    "hugaw ka", "dili ka naligo",
    "puti kaayo murag multo", "gahong nawong", "himbis nawong",
    "dabok", "gahi og ulo", "bugo sa tanan", "wala kay ulinapon",
    "wala kay kwenta", "dili maayo ka", "bastos ka", "supak ka",
    "hambogero", "hambogera", "burikat", "tarantado",
    "grabi ka", "way batasan", "way ugali",

    # ── Weight bullying (most common in PH Grade 6) — added ───
    "tambok", "tambok ka", "tambok kaayo", "taba", "taba mo", "mataba ka",
    "ang taba mo", "ang tambok nimo", "tambok na tambok",
    "baboy", "baboy ka", "baboy ang katawan", "murag baboy",
    "fat ka", "ang fat mo", "chubby", "ang chubby mo", "overweight ka",

    # ── Nose bullying (very common) — added ──────────────────
    "dakog ilong", "dakog ilong mo", "ilong mo murag patatas",
    "ilong mo murag saging", "ilong mo murag bola",
    "pango ka", "pango kaayo", "flat nose ka",
    "pango ang ilong mo", "baboy ang ilong mo", "sarat ang ilong",

    # ── Skin color bullying (very common PH) — added ─────────
    "itom ka", "itom kaayo ka", "uling ka", "murag uling",
    "negro ka", "negra ka", "nag sunog ka", "nasusunog",
    "burnt ka", "gwapa lang kung puti", "pangit kay itom",
    "maputi ka sana",

    # ── Face / eyes bullying — added ─────────────────────────
    "duling ka", "libat ka", "duling ang mata mo",
    "mata mo murag baka", "mata mo murag isda", "dakog mata mo",
    "maliit ang mata mo", "ngilit ang mata",

    # ── Height / size bullying — added ───────────────────────
    "pandak ka", "pandak kaayo", "ang pandak mo", "putot ka",
    "ang liit mo", "ang liit liit mo", "murag bata ka",
    "murag kindergarten", "murag grade one pa",
    "ang taas mo murag poste", "taas na taas",

    # ── Teeth bullying — added ───────────────────────────────
    "ngipon mo murag mais", "ngipon mo murag pader", "bungi ka",
    "bungal ka", "dilaw ang ngipon", "bulok ang ngipon",
    "wala kay ngipon", "ngipon mo murag saging",

    # ── Hair bullying — added ────────────────────────────────
    "kulot ang buhok mo", "mala ang buhok mo", "buhok mo murag walis",
    "buhok mo murag pugad", "walang ayos ang buhok", "malanding buhok",

    # ── Hygiene bullying — added ─────────────────────────────
    "baho ka", "baho mo", "maarte ang amoy mo", "hindi ka naliligo",
    "dili ka naligo", "amoy pawis ka", "amoy ka", "ang baho mo",
    "baho ang katawan mo", "hugaw ka",

    # ── Mocking laughter phrases — added ─────────────────────
    "hala bira", "kadaog nimo", "kalami nimo", "grabi ka",
    "sus ka", "ay sus", "hala ka", "nganong ingon ana ka",

    # ── Social appearance mocking — added ────────────────────
    "baduy ang damit mo", "baduy ka", "luma ang damit mo",
    "ukay ukay lang", "hindi branded", "wala kang style",
    "jologs ka", "jejemon ka", "jologs ang damit",
}

# ─────────────────────────────────────────────────────────────
# LAUGHTER / CASUAL MARKERS
# If these appear with soft triggers = kantiyawan, suppress alert
# Exception: hard trigger + angry tone overrides even laughter
# ─────────────────────────────────────────────────────────────
LAUGHTER_MARKERS = {
    "haha", "hehe", "hihi", "ahaha", "ahahaha",
    "lol", "char", "charot", "joke", "biro",
    "joke lang", "char lang", "naa bay", "sus",
    "grabe", "hala", "peace", "peace out",
    "cge lang", "wala lang", "biro ra",
}

# Backward-compatible names for callers that imported the former local sets.
# The term membership itself is authoritative in detection/severity.py.
HIGH_SEVERITY_WORDS = HIGH_SEVERITY_TERMS
MEDIUM_SEVERITY_WORDS = MEDIUM_SEVERITY_TERMS
LOW_SEVERITY_WORDS = LOW_SEVERITY_TERMS

# ─────────────────────────────────────────────────────────────
# CATEGORY KEYWORD SETS (for classification)
# ─────────────────────────────────────────────────────────────
ACADEMIC_KEYWORDS = {
    "bogo", "bugok", "bulok", "bobo", "tanga", "way utok",
    "retard", "sped", "slow kaayo", "guba og utok", "inutil",
    "gunggong", "stupid", "idiot", "dumb", "moron", "ulol",
    "kuwang", "abno", "abnormal", "pabigat", "sinto sinto",
    "utok bolinaw", "utok munggos", "monggi", "kupal",
    "buang", "ulaga",                       # Grade 6 additions
    "napaka bobo", "ang tanga", "wala kang kwenta",  # sentence additions
}

APPEARANCE_KEYWORDS = {
    "dakog ilong", "pango", "bungi", "uling", "agta",
    "dakog dunggan", "dakog mata", "dakog ulo", "murag",
    "pangit ang nawong", "itim na itim", "nasunog",
    "malaking ilong", "kulisap", "kuto", "utal", "duling",
    "libat", "upaw", "pisot", "giraf", "lugaon",
    "baho og kilikili", "baho og tiil", "baho og baba",
    "baho ng hininga", "amoy pawis", "amoy araw",
    "puno og pimple", "gahong ang nawong", "mala ang buhok",
    "ilong mo murag", "mata mo murag", "ulo mo murag",
    "nawong mo murag", "ngipon mo murag", "negra", "negro",
    "bungal", "unano", "taas kaayo", "gamay kaayo",  # Grade 6 additions
    "ugly", "pangit", "big nose", "flat nose",       # sentence additions
    "bucktooth", "four eyes", "pimple face",
    # ── Appearance-shaming additions (Grade 6 face/body/skin/hair) ──
    "tambok", "taba", "mataba", "baboy", "fat", "chubby",
    "ilong", "itom", "mata", "pandak", "putot", "liit",
    "ngipon", "bulok", "dilaw", "buhok", "kulot", "mala", "nawong",
    "murag baboy", "murag unggoy", "baduy",
}

BODY_KEYWORDS = {
    "tambok", "tambokikoy", "baboy", "putot", "pandak",
    "niwang", "butong", "murag palito", "murag sundang",
    "dako og tiyan", "murag dwende", "murag nuno",
    "murag baka", "murag litson", "mataba", "payat",
    "parang stick", "parang buntis",
    "buto buto", "kalansay",                # Grade 6 additions
    "fat", "fatty", "fatso", "skinny",      # sentence additions
    "too short", "too tall", "smelly", "amoy", "baho",
    # ── Body-shaming additions (Grade 6 weight/size) ──
    "taba", "chubby", "taas", "liit", "buto",
}

EMOTIONAL_KEYWORDS = {
    "hilak nasad", "iiyak na yan", "pikon", "ampon",
    "wala kang kwenta", "walay gustong", "crybaby", "loser",
    "hilakon", "sgeg hilak", "luod kaayo ka", "cringe",
    "bida bida", "oa kaayo", "gidat ugan",
    "walay amigo", "wala kay barkada",      # Grade 6 additions
    "iyakin", "nobody likes you", "wala kang kaibigan",  # sentence additions
    "freak", "weirdo",
}

THREAT_KEYWORDS = {
    "patyon", "kill", "sumbagay", "away ta",
    "suwayi", "papatayin", "mamamatay",
    "bungoan tika", "suntukan ta", "sampalan tika",  # Grade 6 additions
    "kill yourself", "go kill yourself", "patay ka na sana",  # sentence additions
}

# ─────────────────────────────────────────────────────────────
# BISAYA GRADE 6 LEXICON (lexicon/bisaya_bullying.yaml)
# ─────────────────────────────────────────────────────────────
# Insults, threats, self-harm and bare swear words are hard triggers;
# exclusion/pressure phrases are soft (context decides).
_CURATED_TERMS = frozenset(HARD_TRIGGERS | SOFT_TRIGGERS)
# Curated single words and "X ka"/"X tika" forms stay fuzzy even when the
# lexicon also lists them; every other lexicon phrase matches exactly.
_CORE_CURATED = frozenset(
    term for term in _CURATED_TERMS
    if len(term.split()) == 1 or term.split()[-1] in ("ka", "tika", "taka")
)
HARD_TRIGGERS |= LEXICON.texts(
    LEX_INSULT, LEX_THREAT, LEX_SELF_HARM, LEX_SWEAR, LEX_SEVERE, LEX_REQUEST,
)
SOFT_TRIGGERS |= LEXICON.texts(LEX_CONTEXT)
END_ONLY_TERMS = LEXICON.end_only

# A4 v5 sentences (lexicon/v5, detection/lexicon_v5.py). Phrases the lists
# above already hold keep their existing rules; the rest carry their v5
# trigger rule, applied in detection/severity.py and detection/fusion.py.
lexicon_v5.register_legacy(
    HARD_TRIGGERS | SOFT_TRIGGERS | _severity.HIGH_SEVERITY_TERMS
    | _severity.MEDIUM_SEVERITY_TERMS | _severity.LOW_SEVERITY_TERMS
    | _severity.MEDIUM_FLOOR_TERMS | _severity.DESCRIPTIVE_TERMS
    | _severity.SOCIAL_EXCLUSION_TERMS
)
_V5_ACTIVE = lexicon_v5.active_phrases()
_add_mishearings(lexicon_v5.asr_mishearings())
HARD_TRIGGERS |= {
    text for text, phrase in _V5_ACTIVE.items()
    if phrase.rule != lexicon_v5.EXPRESSION_ONLY
}
SOFT_TRIGGERS |= {
    text for text, phrase in _V5_ACTIVE.items()
    if phrase.rule == lexicon_v5.EXPRESSION_ONLY
}

# ─────────────────────────────────────────────────────────────
# COMBINED SET
# ─────────────────────────────────────────────────────────────
ALL_BLACKLIST = HARD_TRIGGERS | SOFT_TRIGGERS


# ─────────────────────────────────────────────────────────────
# APPEARANCE / BODY "DIRECT" ROOTS
# These are appearance/body terms that can contribute single-event evidence
# when synchronized audio provides raised/uneven-voice support. The audio gate lives in
# detection/aggression.py (process_with_audio). Matched as substrings
# against the blacklist terms that were detected, so a root like
# "baboy" covers "baboy ka", "murag baboy", "baboy ang ilong mo".
# ─────────────────────────────────────────────────────────────
APPEARANCE_DIRECT_ROOTS = {
    # weight / body
    "baboy", "tambok", "taba", "mataba", "fat", "chubby", "overweight",
    "pandak", "putot", "liit", "taas", "niwang", "kalansay",
    # nose / face
    "pango", "ilong", "nawong",
    # skin color
    "itom", "uling", "negro", "negra", "agta",
    # eyes
    "duling", "libat", "mata",
    # teeth
    "bungi", "bungal", "ngipon", "dilaw",
    # hygiene
    "baho", "amoy", "hugaw",
    # hair
    "kulot", "buhok",
    # animal comparisons
    "unggoy", "hayop", "iro", "manok", "aso",
    # style / general ugly
    "baduy", "jologs", "pangit", "ugly",
}


# ─────────────────────────────────────────────────────────────
# PHONETIC VARIANTS
# Whisper-tiny mishears specific Bisaya words in *predictable* ways
# (young high-pitched voices + int8 model). Rather than loosen the
# fuzzy threshold globally (unsafe on short words), we rewrite these
# known mishearings to the canonical blacklist word BEFORE matching.
# Keys are what Whisper *writes*; values are the real word.
# ─────────────────────────────────────────────────────────────
PHONETIC_VARIANTS = {
    # Whisper hears → actual blacklist word
    "bubo":     "bobo",
    "boba":     "bobo",
    "bubo ka":  "bobo",
    "bugo":     "bogo",
    "buga":     "bogo",
    "bugog":    "bugok",
    "bolok":    "bulok",
    "buluk":    "bulok",
    "boluk":    "bulok",
    "pangid":   "pangit",
    "panget":   "pangit",
    "tambok":   "tambok",
    "tambuk":   "tambok",
    "gagu":     "gago",
    "gagu ka":  "gago",
    "yava":     "yawa",
    "yaba":     "yawa",
    "iawa":     "yawa",
    "tanga":    "tanga",
    "tanka":    "tanga",
    "bobu":     "bobo",
    "bubu":     "bobo",
    "bugu":     "bogo",
    "hilak":    "hilak nasad",
    "hila":     "hilak nasad",
    "pikon":    "pikon",
    "pican":    "pikon",
    "ampon":    "ampon",
    "hampon":   "ampon",
    # FIX 1 — removed single-word "dakog"/"dakug" → "dakog ilong" mappings.
    # They injected "ilong" into every dakog phrase ("dakog mata mo" became
    # "dakog ilong mata mo"). Only the multi-word dakog variants below are safe.
    "pango":    "pango",
    "panga":    "pango",
    "uling":    "uling",
    "ulin":     "uling",
    "bungi":    "bungi",
    "bunge":    "bungi",

    # ── Field-observed Grade 6 mishearings (added) ─────────────────────────
    # Only genuinely NEW keys below; entries already mapped above (bugo, pangid,
    # panget, pang, tambuk, gagu, yava/yaba/iawa, hilak, dakog, pango, ulin,
    # bunge, …) and pointless single-word self-maps are intentionally omitted.

    # dakog ilong
    "daku bilong":  "dakog ilong",
    "dacoge illan": "dakog ilong",
    "dakog bilong": "dakog ilong",
    "dako ilong":   "dakog ilong",
    "dakong ilong": "dakog ilong",
    "dakog along":  "dakog ilong",
    "daku along":   "dakog ilong",
    # dakog mata
    "dakog matha":  "dakog mata",
    "daku mata":    "dakog mata",
    "dacoge mata":  "dakog mata",
    "dakog mato":   "dakog mata",
    # pangit
    "bangit":       "pangit",
    "banggit":      "pangit",
    # dakog dunggan
    "dakog dungan": "dakog dunggan",
    "daku dunggan": "dakog dunggan",
    "dakog dongan": "dakog dunggan",
    # tambok
    "tambog":       "tambok",
    "thambok":      "tambok",
    # pango — NOTE: do NOT collapse "pango ka" → "pango"; "pango ka" is now a
    # HARD/high-severity directed insult and must survive to match as-is.
    "panggo":       "pango",
    # bungi
    "bongi":        "bungi",
    # uling
    "ooling":       "uling",
    # hilak nasad — keep the 2-word form intact (avoids "hilak nasad nasad")
    "hilak nasad":  "hilak nasad",
    "hila nasad":   "hilak nasad",
    # bogo
    "boga":         "bogo",
    "bogoh":        "bogo",
    # yawa
    "yowa":         "yawa",
    # niwang
    "niwangan":     "niwang",
    "niwag":        "niwang",

    # ── Grade 6 Bisaya (Davao) — field-observed, added ─────────────────────
    "bwang":        "buang",
    "buyang":       "buang",
    "bongal":       "bungal",
    "onano":        "unano",

    # ── English contraction / mishearing normalization (added) ─────────────
    # clean_text turns "you're" -> "you re"; map the no-apostrophe spellings to
    # the same spaced form so the "you re ..." terms match. Bare "your" is NOT
    # mapped (too common); only the wrong-grammar 2-word insults are.
    # NOTE: deliberately NO "X" -> "X mo" Tagalog maps — those reintroduce the
    # dakog-style injection bug ("napaka bobo mo" -> "napaka bobo mo mo"), and
    # the base words (bobo/tanga/walang kwenta/pangit) already catch them.
    "youre":        "you re",
    "your stupid":  "you re stupid",
    "your dumb":    "you re dumb",
    "your ugly":    "you re ugly",
    "your fat":     "you re fat",

    # ── Appearance-word mishearings (added) ────────────────────────────────
    # Only genuinely new keys: pure self-maps (tambok→tambok, etc.) and keys
    # already mapped above (tambuk, thambok, tambog, panggo, bunge, bongal) are
    # intentionally omitted (see convention note above).
    "itum":             "itom",
    "eetom":            "itom",
    "doling":           "duling",
    "pooling":          "duling",
    "pundak":           "pandak",
    "pongo":            "pango",
    "bonggi":           "bungi",
    "koulot":           "kulot",
    "baaduy":           "baduy",
    "murag babuy":      "murag baboy",
    "murag ungoy":      "murag unggoy",
    "murag unggo":      "murag unggoy",
    "mukha kang babuy": "mukha kang baboy",

    # ── Appearance/body mishearings — batch 2 (added) ──────────────────────
    # DELIBERATELY OMITTED two requested maps that would cause false alarms:
    #   "tawa" -> "taba"  ("tawa" = laugh; would flag every laugh as fat-shaming)
    #   "babay" -> "baboy" ("babay" = bye; would flag goodbyes as "pig")
    # Self-maps (tambok/taba/pango/uling…) and existing keys are omitted too.
    "baboi":     "baboy",
    "babuy":     "baboy",
    "baboi ka":  "baboy ka",
    "babuy ka":  "baboy ka",
    "danbok":    "tambok",
    "tanbok":    "tambok",
    "thaba":     "taba",
    "dooling":   "duling",
    "pondak":    "pandak",
}


def apply_phonetic_variants(text: str) -> str:
    """Rewrite known Whisper mishearings to their canonical blacklist word.
    Greedy: tries a two-word phrase match (e.g. 'bubo ka') before falling back
    to single-word substitution. Operates on already-cleaned lowercase text."""
    words = text.split()
    result = []
    i = 0
    while i < len(words):
        # Try two-word match first
        if i + 1 < len(words):
            two_word = words[i] + ' ' + words[i + 1]
            if two_word in PHONETIC_VARIANTS:
                result.append(PHONETIC_VARIANTS[two_word])
                i += 2
                continue
        # Try single word match
        if words[i] in PHONETIC_VARIANTS:
            result.append(PHONETIC_VARIANTS[words[i]])
        else:
            result.append(words[i])
        i += 1
    corrected = ' '.join(result)
    if corrected != text:
        print(f"[VARIANTS] '{text}' → '{corrected}'")
    return corrected


def clean_text(text: str) -> str:
    return normalize_text(text)


def get_word_severity(word: str) -> str:
    return calculate_severity([word]).level


def categories_for_terms(terms) -> list:
    """Category labels for accepted terms (same rules check_transcript uses)."""

    categories = []
    for w in terms:
        if any(a in w for a in ACADEMIC_KEYWORDS):
            categories.append("academic_shaming")
        if any(a in w for a in APPEARANCE_KEYWORDS):
            categories.append("appearance_shaming")
        if any(b in w for b in BODY_KEYWORDS):
            categories.append("body_shaming")
        if any(e in w for e in EMOTIONAL_KEYWORDS):
            categories.append("emotional_taunting")
        if any(t in w for t in THREAT_KEYWORDS):
            categories.append("threat")
    return list(dict.fromkeys(categories))


def restrict_to_terms(result: dict, keep_terms, transcript: str) -> dict:
    """Return ``result`` with only ``keep_terms`` left as detected terms.

    Used by the false-alarm filters after check_transcript: dropped terms leave
    every term list, and severity and categories are recomputed from the rest.
    """

    keep = set(keep_terms or ())
    restricted = dict(result)
    restricted["detected_words"] = [t for t in result.get("detected_words", []) if t in keep]
    restricted["hard_hits"] = [t for t in result.get("hard_hits", []) if t in keep]
    restricted["soft_hits"] = [t for t in result.get("soft_hits", []) if t in keep]
    restricted["matched_terms"] = [
        item for item in result.get("matched_terms", [])
        if not isinstance(item, dict) or item.get("term") in keep
    ]
    restricted["term_provenance"] = [
        item for item in result.get("term_provenance", [])
        if not isinstance(item, dict) or item.get("term") in keep
    ]
    remaining = restricted["detected_words"]
    restricted["has_profanity"] = bool(remaining)
    restricted["word_count"] = len(remaining)
    restricted["match_accepted_count"] = len(remaining)
    restricted["categories"] = categories_for_terms(remaining)
    decision = calculate_severity(
        remaining,
        transcript=transcript,
        laughter_present=bool(result.get("is_casual")),
    )
    restricted["severity"] = decision.level
    restricted["severity_evidence"] = decision.evidence()
    return restricted


# Sound-alike correction of Whisper mishearings (detection/soundalike.py).
# The explicit MISHEARINGS table always applies; this switches the fuzzy
# sound-alike layer. Module-level so the offline evaluator can toggle it.
SOUNDALIKE_ENABLED = SOUNDALIKE_MATCH
# The explicit MISHEARINGS table. Always on in production; the evaluator
# switches it off only to reproduce the pre-correction baseline.
MISHEARINGS_ENABLED = True


def _correction_terms():
    backend = tuple(item.term for item in get_backend_terms())
    return _correction_terms_for(backend)


_CORRECTION_CACHE = {}


def _correction_terms_for(backend_terms):
    cached = _CORRECTION_CACHE.get(backend_terms)
    if cached is None:
        # A4 v5 draft sentences match only as written (plus their listed ASR
        # spellings): sound-alike guesses toward them ("sipa" -> "sipa a")
        # would invent alerts.
        terms = tuple(sorted((ALL_BLACKLIST - _V5_ACTIVE.keys()) | set(backend_terms)))
        # Single words that may match with one differing sound: hard insults
        # only. Descriptive words ("short", "ugly") must match exactly.
        fuzzy = frozenset(
            term for term in HARD_TRIGGERS
            if " " not in term and term not in DESCRIPTIVE_TERMS
        )
        # Lexicon pattern variants match exactly (spelling folded), never
        # "close enough": hundreds of fuzzy targets would invent insults.
        # Curated core forms ("patyon tika") keep sound-alike matching.
        exact_only = (LEXICON.generated | frozenset(_V5_ACTIVE)) - _CORE_CURATED
        cached = (terms, fuzzy - exact_only, exact_only)
        _CORRECTION_CACHE.clear()
        _CORRECTION_CACHE[backend_terms] = cached
    return cached


# Languages the transcriber may report for English speech.
_ENGLISH_CODES = frozenset({"en", "eng", "english"})


def is_english(language) -> bool:
    """True when the transcriber detected English."""

    return str(language or "").strip().lower() in _ENGLISH_CODES


def correct_for_matching(transcript: str, language=None):
    """Mishearing/sound-alike correction used before every match.

    English transcripts get word-for-word spelling variants only: no Bisaya
    sound-alike guesses ("cut to" is never "kuto").
    """

    terms, fuzzy, exact_only = _correction_terms()
    return correct_transcript(
        transcript,
        terms,
        fuzzy_terms=fuzzy,
        exact_terms=exact_only,
        soundalike=SOUNDALIKE_ENABLED,
        mishearings=MISHEARINGS_ENABLED,
        variants_only=is_english(language),
    )


def drop_turned_off_terms(hits, transcript: str):
    """Split ``hits`` into (kept, dropped) by the school's turned-off words.

    A hit is dropped when it is a turned-off word, or when it sits inside a
    turned-off phrase that was said: turning off "tambok ka" must also stop the
    built-in word "tambok" from alerting on that phrase.
    """

    turned_off = school_policy.disabled_terms()
    if not turned_off:
        return list(hits), []
    said = [term for term in turned_off if _exact_match(term, transcript)]
    kept, dropped = [], []
    for hit in hits:
        if hit in turned_off or any(_exact_match(hit, phrase) for phrase in said):
            dropped.append(hit)
        else:
            kept.append(hit)
    return kept, dropped


def check_transcript(transcript: str, language=None) -> dict:
    original_transcript = transcript
    correction = correct_for_matching(transcript, language)
    if correction.corrections:
        # Match, judge context and severity on the corrected words. The
        # caller keeps the original transcript as the evidence of record.
        transcript = correction.text
        print(
            "[SOUNDALIKE] corrections="
            + ",".join(f"{c.kind}:{c.term}" for c in correction.corrections)
        )
    text = clean_text(transcript)

    # Match the original source so a phrase cannot be assembled across a strong
    # punctuation boundary that disappeared from normalized display text.
    hard_hits = _find_hits(HARD_TRIGGERS, transcript)
    if transcript != original_transcript:
        # A4 v5 sentences count as written too, even when a sound-alike
        # rewrite changed a word ("You're so gay" must not need "so ugly").
        original_hits = [
            term for term in _find_hits(_V5_ACTIVE.keys(), original_transcript)
            if term in HARD_TRIGGERS and term not in hard_hits
        ]
        # Negation/quoting is judged on the words as said ("dili ka tonto").
        kept = apply_harmless_context_rules(
            clean_text(original_transcript), original_hits,
        ).accepted_terms
        hard_hits.extend(term for term in original_hits if term in kept)
    soft_hits = _find_hits(SOFT_TRIGGERS, transcript)
    # A4 v5 regex patterns (vetted against safe/everyday sentences at load).
    for span in lexicon_v5.match_patterns(transcript):
        if span not in hard_hits and span not in soft_hits:
            hard_hits.append(span)
    laughing = _find_hits(LAUGHTER_MARKERS, transcript)

    # Backend dictionary entries participate in detection without bypassing the
    # existing context/acoustic safeguards. Entries already present in the local
    # hard list retain that classification; new remote entries are soft evidence.
    backend_matches = match_backend_terms(transcript)
    for matched in backend_matches:
        if matched.term in HARD_TRIGGERS:
            if matched.term not in hard_hits:
                hard_hits.append(matched.term)
        elif matched.term not in soft_hits:
            soft_hits.append(matched.term)

    # Safety: a term must never count as BOTH hard and soft (e.g. a word listed
    # in both sets), otherwise one hard word alone would trip the hard+soft rule.
    soft_hits = [w for w in soft_hits if w not in HARD_TRIGGERS]

    # End-of-sentence phrases ("pangita nimo oy") count only when nothing
    # follows them; "pangita nimo oy ang libro" is "look for the book". This
    # also covers the same text arriving through the backend dictionary.
    misplaced_hits = [
        term for term in hard_hits + soft_hits
        if term in END_ONLY_TERMS and not phrase_ends_segment(term, transcript)
    ]
    if misplaced_hits:
        hard_hits = [term for term in hard_hits if term not in misplaced_hits]
        soft_hits = [term for term in soft_hits if term not in misplaced_hits]

    # Words this school turned off never alert, even from the built-in lists.
    hard_hits, dropped_hard = drop_turned_off_terms(hard_hits, transcript)
    soft_hits, dropped_soft = drop_turned_off_terms(soft_hits, transcript)
    turned_off_hits = dropped_hard + dropped_soft
    if turned_off_hits:
        print(f"[SCHOOL_CONFIG] turned_off_terms_dropped={len(turned_off_hits)}")

    candidate_terms = list(dict.fromkeys(hard_hits + soft_hits))
    context_result = apply_harmless_context_rules(text, candidate_terms)
    accepted_terms = set(context_result.accepted_terms)
    hard_hits = [term for term in hard_hits if term in accepted_terms]
    soft_hits = [term for term in soft_hits if term in accepted_terms]

    has_hard      = len(hard_hits) > 0
    has_soft      = len(soft_hits) >= 1
    is_casual     = len(laughing) > 0
    # FIX 3/4 — a single soft hit now counts as profanity DETECTION so the
    # audio-primary path (FIX 4) can confirm it by tone/YAMNet. The old "2+ soft"
    # gate was a TEXT-ONLY false-alarm guard from before audio was wired in; that
    # guard now lives downstream (Track A needs aggressive audio; Track B still
    # requires 2+ soft / repetition — see aggression.process_text Layer 2), so a
    # lone soft word can never alert on the quiet path.
    has_profanity = has_hard or has_soft

    all_detected = list(dict.fromkeys(hard_hits + soft_hits))
    suppressed_terms = [
        {"term": item.term, "reason": item.reason}
        for item in context_result.suppressed_terms
    ]
    matched_terms = build_matched_terms(
        transcript,
        all_detected,
        excluded_terms=[
            *(item["term"] for item in suppressed_terms),
            *turned_off_hits,
            *misplaced_hits,
            *school_policy.disabled_terms(),
        ],
    )
    correction_evidence = [item.evidence() for item in correction.corrections]
    term_provenance = build_term_provenance(
        original_transcript,
        transcript,
        all_detected,
        correction_evidence,
    )

    severity_decision = calculate_severity(
        all_detected,
        transcript=transcript,
        laughter_present=is_casual,
    )

    categories = categories_for_terms(all_detected)

    return {
        "has_profanity":  has_profanity,
        "detected_words": all_detected,
        "hard_hits":      hard_hits,
        "soft_hits":      soft_hits,
        "is_casual":      is_casual,
        "severity":       severity_decision.level,
        "severity_evidence": severity_decision.evidence(),
        "categories":     list(dict.fromkeys(categories)),
        "word_count":     len(all_detected),
        "checked_text":   text,
        "matched_terms":  matched_terms,
        "term_provenance": term_provenance,
        "match_candidate_count": len(candidate_terms),
        "match_accepted_count": len(all_detected),
        "match_suppressed_count": len(suppressed_terms),
        "suppressed_terms": suppressed_terms,
        "context_suppressed_all": bool(
            candidate_terms and not all_detected and suppressed_terms
        ),
        "match_text": transcript if transcript != original_transcript else "",
        "corrections": correction_evidence,
    }


# --- Backward-compat shims --------------------------------------------------
# The legacy Vosk path (model/vosk_detect.py) imports these. The live pipeline
# now uses check_transcript() via model/whisper_stt.py, but these keep the old
# module importable so nothing breaks if it is loaded.
def contains_blacklisted_word(text: str) -> bool:
    return check_transcript(text)["has_profanity"]


def get_detected_words(text: str) -> List[str]:
    return check_transcript(text)["detected_words"]
