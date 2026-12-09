import re

# ==============================================================================
# 1. URL, MEDIA HOST & OPENGRAPH EXTRACTION REGEXES
# ==============================================================================
YT_REGEX = re.compile(
    r'(https?://)?((?:www|m|music)\.)?'
    r'(youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/|youtube\.com/live/|youtube\.com/embed/)'
    r'([\w-]+)',
    re.IGNORECASE
)
TENOR_REGEX = re.compile(r'tenor\.com/(?:view|[a-z]{2}/view)/([a-zA-Z0-9-]+)-gif', re.IGNORECASE)
GIPHY_REGEX = re.compile(r'giphy\.com/(?:gifs|stickers)/(?:[a-zA-Z0-9]+-)*([a-zA-Z0-9-]+)', re.IGNORECASE)
KLIPY_REGEX = re.compile(r'klipy\.com/gifs/([a-zA-Z0-9-]+)', re.IGNORECASE)
DIRECT_GIF_URL_REGEX = re.compile(
    r'https?://\S+/([a-zA-Z0-9_\-]{3,})\.(?:gif|webp|mp4|webm)(?:\?\S*)?',
    re.IGNORECASE
)
DIRECT_MEDIA_URL_REGEX = re.compile(
    r'https?://\S+\.(?:png|jpg|jpeg|webp|gif|apng|mp4|mov|webm)(?:\?\S*)?',
    re.IGNORECASE
)
KNOWN_MEDIA_HOST_REGEX = re.compile(
    r'https?://(?:[\w\-]+\.)?(?:'
    r'tenor\.com|giphy\.com|klipy\.com|imgur\.com|i\.imgur\.com|'
    r'cdn\.discordapp\.com|media\.discordapp\.net|i\.redd\.it|v\.redd\.it|'
    r'pbs\.twimg\.com|video\.twimg\.com|streamable\.com|catbox\.moe|files\.catbox\.moe'
    r')/\S+',
    re.IGNORECASE
)
URL_REGEX = re.compile(r'https?://\S+')
MARKDOWN_URL_WRAP_REGEX = re.compile(r'\[([^\]]+)\]\((https?://[^\s\)]+)\)')

OG_VIDEO_REGEX_1 = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:video|og:video:secure_url|og:video:url|twitter:player:stream)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE
)
OG_VIDEO_REGEX_2 = re.compile(
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:video|og:video:secure_url|og:video:url|twitter:player:stream)["\']',
    re.IGNORECASE
)
OG_IMAGE_REGEX_1 = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image|og:image:url|og:image:secure_url)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE
)
OG_IMAGE_REGEX_2 = re.compile(
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:image|twitter:image|og:image:url|og:image:secure_url)["\']',
    re.IGNORECASE
)

# ==============================================================================
# 2. MEMORY TAGS, HEARSAY FILTERING, RELATIONSHIP & IDF RETRIEVAL CONSTANTS
# ==============================================================================
LEARN_USER_EXTRACT_REGEX = re.compile(
    r'(?:!LEARN_USER|\[LEARN_USER)\s*[|:]\s*([^\|\n:—]+?)\s*(?:\||:\s+|\s+[\-—]\s+)\s*([^\]\n]+)\]?',
    re.IGNORECASE
)
LEARN_USER_STRIP_REGEX = re.compile(
    r'(?:!LEARN_USER|\[LEARN_USER)\s*[|:][^\]\n]*\]?',
    re.IGNORECASE
)
LEARN_GENERAL_EXTRACT_REGEX = re.compile(
    r'(?:!LEARN_GENERAL(?:_FACT|_KNOWLEDGE)?|\[LEARN_GENERAL(?:_FACT|_KNOWLEDGE)?)\s*[|:]\s*([^\]\n]+)\]?',
    re.IGNORECASE
)
LEARN_GENERAL_STRIP_REGEX = re.compile(
    r'(?:!LEARN_GENERAL(?:_FACT|_KNOWLEDGE)?|\[LEARN_GENERAL(?:_FACT|_KNOWLEDGE)?)\s*[|:][^\]\n]*\]?',
    re.IGNORECASE
)
LEARN_EXTRACT_REGEX = re.compile(
    r'(?:!LEARN(?:_SERVER|_LORE|_FACT)?|\[LEARN(?:_SERVER|_LORE|_FACT)?)(?!_USER|_GENERAL)\s*[|:]\s*([^\]\n]+)\]?',
    re.IGNORECASE
)
LEARN_STRIP_REGEX = re.compile(
    r'(?:!LEARN(?:_SERVER|_LORE|_FACT)?|\[LEARN(?:_SERVER|_LORE|_FACT)?)(?!_USER|_GENERAL)\s*[|:][^\]\n]*\]?',
    re.IGNORECASE
)

# Hearsay & Reported Speech Detection
THIRD_PARTY_REPORT_REGEX = re.compile(
    r'\b(?:'
    r'(?:i\s+(?:said|told\s+\w+|mentioned|heard|read|saw)\s+(?:that\s+)?)?'
    r'(?:they|them|he|him|she|her|someone|somebody|people|everyone|bro|dude|guy|girl|chat|'
    r'my\s+(?:friend|friends|coworker|boss|brother|sister|mom|dad|ex|roommate|partner|wife|husband|bf|gf|cousin|uncle|aunt)|'
    r'a\s+(?:friend|guy|girl|person|user)|@[a-zA-Z0-9_\-\.]+)\s+'
    r'(?:said|says|say|told\s+(?:me|us|him|her|them)|claimed|claims|mentioned|thinks|thought|asked|wrote|posted|kept\s+saying|were\s+saying|was\s+saying)'
    r'|according\s+to\s+(?:them|him|her|someone|@[a-zA-Z0-9_\-\.]+)'
    r'|quoting\s+(?:them|him|her|someone)'
    r')\b',
    re.IGNORECASE
)
FACT_HEARSAY_PREFIX_REGEX = re.compile(
    r'\b(?:said\s+that\s+(?:they|he|she|someone)|told\s+\w+\s+that\s+(?:they|he|she)|'
    r'(?:they|he|she|someone)\s+(?:said|told|claimed|thinks|thought))\b',
    re.IGNORECASE
)
FIRST_PERSON_SELF_REF_REGEX = re.compile(
    r"\b(?:i|i['’]m|im|i['’]ve|ive|i['’]d|id|i['’]ll|my|me|myself|mine)\b",
    re.IGNORECASE
)

# Detects when a user states or corrects a personal/identity fact, preference, project, or notable situation
PERSONAL_FACT_STATEMENT_REGEX = re.compile(
    r"\b(?:"
    r"(?:i\s+am|i['’]m|im)\s+(?:a\s+|an\s+)?(?:man|guy|dude|boy|male|woman|girl|lady|gal|female|non[\s\-]?binary|enby|"
    r"\d{2}\s+years?\s+old|married|single|engaged|studying|majoring\s+in|working\s+(?:on|as|at)|building|making|learning|playing|grinding|maining|a\s+student|a\s+developer|an?\s+engineer)"
    r"|(?:i\s+am|i['’]m|im)\s+not\s+a\s+(?:woman|girl|lady|man|guy|dude|boy)"
    r"|my\s+(?:pronouns?|name|real\s+name|age|wife|husband|spouse|partner|job|major|degree|birthday|favorite|main|cat|dog|pet|pc|gpu|cpu|car|game|project)\b"
    r"|i\s+(?:go\s+by|use)\s+(?:he/him|she/her|they/them)"
    r"|i\s+(?:really\s+)?(?:love|like|hate|dislike|prefer|main|play|built|bought|got|started|finished|moved\s+to|work\s+at|study)\b"
    r"|(?:please\s+|could\s+you\s+|can\s+you\s+|would\s+you\s+)?(?:not|never|stop|don['’]?t|dont)\s+(?:call\s+me|calling\s+me|refer\s+to\s+me\s+as|call\s+us)\b"
    r"|(?:please\s+)?call\s+me\s+[a-z0-9_\-]{2,}"
    r"|(?:remember\s+that|don['’]?t\s+forget|dont\s+forget|keep\s+in\s+mind|note\s+that|for\s+the\s+record)\b"
    r")\b",
    re.IGNORECASE
)

# Identifies core personal identity facts (gender, pronouns, name, age, spouse) that should always
# be visible to the bot for the Current Speaker so the bot never misgenders or forgets who they are
CORE_IDENTITY_FACT_REGEX = re.compile(
    r"\b(?:"
    r"male|female|man|woman|guy|girl|gentleman|lady|non[\s\-]?binary|enby|gender|pronouns?|"
    r"he/him|she/her|they/them|his/him|her/hers|"
    r"years?\s+old|age\s+is|born\s+in|"
    r"name\s+is|goes\s+by|called|call\s+them|called\s+sweetie|being\s+called|prefers?\s+not\s+to\s+be\s+called|dislikes?\s+being\s+called|boundary|"
    r"married|wife|husband|spouse|fianc[eé]e?"
    r")\b",
    re.IGNORECASE
)

# Situational Awareness Classification Regexes (distinguishes venting about a game/bug from hostility toward the bot)
SITUATIONAL_VENTING_REGEX = re.compile(
    r"\b(?:"
    r"crashed|crashing|froze|freezing|lagging|lagged|bugged|glitched|broke|broken|"
    r"wiped|died|killed\s+me|one[\s\-]?shot|lost\s+my|corrupted|blue[\s\-]?screen|bsod|"
    r"tilted|frustrat\w+|annoying\s+(?:bug|boss|level|game|error|update|match|team)|"
    r"(?:this|that|the|my)\s+(?:game|boss|code|compiler|pc|gpu|driver|server|update|match|quest|raid)\s+is\s+(?:trash|garbage|stupid|dumb|broken|awful|cooked|scuffed)"
    r")\b",
    re.IGNORECASE
)

SITUATIONAL_CELEBRATION_REGEX = re.compile(
    r"\b(?:"
    r"finally\s+(?:beat|finished|fixed|got|passed|built|solved)|"
    r"let['’]?s\s+go+|lesgo+|we\s+won|i\s+won|got\s+an?\s+a\b|\b99%|\b100%|"
    r"level(?:ed)?\s+up|new\s+pb|personal\s+best|unlocked|upgraded|promoted|clutch|nailed\s+it"
    r")\b",
    re.IGNORECASE
)

SITUATIONAL_HELP_SEEKING_REGEX = re.compile(
    r"\b(?:"
    r"how\s+do\s+(?:i|you|we)|anyone\s+know\s+how|can\s+(?:you|someone)\s+(?:help|explain)|"
    r"what\s+(?:is\s+the\s+best|should\s+i)|why\s+(?:is\s+my|does\s+my)|"
    r"any\s+(?:tips|advice|recommendations)|stuck\s+on|need\s+help"
    r")\b",
    re.IGNORECASE
)

# Universal Relational & Social Signal Regexes (Persona-Agnostic for Any Bot or User)
SITUATIONAL_SHARED_BOND_REGEX = re.compile(
    r"\b(?:"
    r"you['’]?re\s+(?:so\s+|totally\s+|completely\s+|dead\s+)?right|i\s+agree(?:\s+with\s+you)?|"
    r"good\s+point|fair\s+point|great\s+point|exactly\s+what\s+i|on\s+your\s+side|team\s+\w+|"
    r"backed\s+(?:me|you)\s+up|got\s+your\s+back|w\s+bot|goat\w*|real\s+one|my\s+goat|"
    r"we\s+both|same\s+here|twinning|glad\s+you['’]?re\s+here"
    r")\b",
    re.IGNORECASE
)

AFFECTION_GIFT_OR_CARE_REGEX = re.compile(
    r"\b(?:"
    r"headpats?|pats?\s+head|scritches|chin\s+scratch\w*|ear\s+scratch\w*|belly\s+rub\w*|"
    r"treats?|snacks?|gift|present|coffee|tea|espresso|latte|boba|cookie\w*|cake|pizza|tacos?|"
    r"salmon|tuna|sashimi|catnip|churu|hugs?|cuddles?|snuggles?|high[\s\-]?five|cheers\b|"
    r"for\s+you|brought\s+you|made\s+you|proud\s+of\s+you"
    r")\b",
    re.IGNORECASE
)

PLAYFUL_BANTER_OR_RIVALRY_REGEX = re.compile(
    r"\b(?:"
    r"skill\s+issue|ratio\b|outclassed|amateur|dork|nerd|goober|gremlin|tsundere|"
    r"drama\s+queen|salty|ragebait\w*|bet\s+you\s+can['’]?t|nice\s+try|weak\s+roast|"
    r"is\s+that\s+all\s+you['’]?ve\s+got|fight\s+me|1v1\b|overrated|mid\b"
    r")\b",
    re.IGNORECASE
)

RELATIONSHIP_QUERY_REGEX = re.compile(
    r"\b(?:"
    r"what\s+do\s+you\s+think\s+(?:of|about)|how\s+do\s+you\s+feel\s+about|"
    r"do\s+you\s+(?:like|love|hate|trust|know|get\s+along\s+with)|who\s+is\s+your\s+(?:favorite|best\s+friend|rival)|"
    r"are\s+you\s+(?:friends|close|rivals|cool)\s+with|your\s+(?:opinion|thoughts)\s+on|"
    r"relationship\s+with|who\s+do\s+you\s+like\s+(?:more|best)"
    r")\b",
    re.IGNORECASE
)

THIRD_PARTY_DEFENSE_OR_PRAISE_REGEX = re.compile(
    r"\b(?:"
    r"be\s+nice\s+to|leave\s+.{1,25}\s+alone|don['’]?t\s+be\s+(?:mean|rude)\s+to|"
    r"apologize\s+to|stop\s+(?:bullying|picking\s+on|being\s+mean\s+to)|"
    r"i\s+(?:love|like|adore|respect|appreciate)\s+"
    r")\b",
    re.IGNORECASE
)

# Phase 1: Reunion, Episodic Session Chapters, Social Graph & Server-Join Welcome Constants
REUNION_ABSENCE_SECONDS = 172800.0  # 48 hours of absence triggers a Warm Reunion note for liked regulars
EPISODIC_MIN_SESSION_MSGS = 6       # Minimum non-system messages in a completed session to archive an Episodic Chapter
MAX_EPISODIC_CHAPTERS = 12          # Maximum rolling episodic session chapters stored per channel

SOCIAL_GRAPH_COMMAND_REGEX = re.compile(
    r'!(?:relationships|socialgraph|bonds|standing)\b',
    re.IGNORECASE
)
CHAPTERS_COMMAND_REGEX = re.compile(
    r'!(?:chapters|episodes|recap|storysofar)\b',
    re.IGNORECASE
)
WELCOME_ADMIN_COMMAND_REGEX = re.compile(
    r'admin\s+welcome\s+(on|off|status|test)\b',
    re.IGNORECASE
)

# Generic conversational words that must NOT single-handedly trigger long-term memory injection
LOW_INFORMATION_RETRIEVAL_WORDS = frozenset({
    "game", "games", "gaming", "play", "played", "playing", "player", "players",
    "work", "works", "worked", "working", "make", "makes", "made", "making",
    "take", "takes", "took", "taking", "give", "gives", "gave", "giving",
    "look", "looks", "looked", "looking", "feel", "feels", "felt", "feeling",
    "want", "wants", "wanted", "need", "needs", "needed", "use", "used", "using",
    "year", "years", "month", "months", "week", "weeks", "world", "life", "live",
    "lives", "lived", "living", "part", "parts", "side", "sides", "kind", "kinds",
    "type", "types", "sort", "sorts", "real", "true", "hard", "easy", "high",
    "long", "full", "open", "free", "next", "last", "same", "different", "other",
    "others", "another", "important", "funny", "cool", "nice", "weird", "crazy",
    "wild", "good", "great", "best", "better", "worse", "worst", "bad", "big",
    "small", "old", "new", "young", "first", "second", "third", "place", "point",
    "points", "case", "cases", "fact", "facts", "idea", "ideas", "question",
    "questions", "answer", "answers", "number", "numbers", "group", "problem",
    "problems", "hand", "hands", "head", "eyes", "face", "room", "home", "house",
    "water", "food", "money", "power", "name", "names", "book", "books", "story",
    "stories", "line", "lines", "word", "words", "friend", "friends", "guys",
    "dude", "bruh", "chat", "post", "posts", "posted", "message", "messages"
})

# ==============================================================================
# 3. MEDIA EXTRACTION, CLEANSING & ANTI-REPETITION PATTERNS
# ==============================================================================
MEME_GEN_REGEX = re.compile(r'\[\s*MEME_GEN\s*:\s*(.*?)\s*\]', re.IGNORECASE | re.DOTALL)
UNCLOSED_MEME_GEN_REGEX = re.compile(r'\[\s*MEME_GEN\s*:\s*([^\]]{10,})$', re.IGNORECASE | re.DOTALL)
IMAGE_GEN_REGEX = re.compile(r'\[\s*IMAGE_GEN\s*:\s*(.*?)\s*\]', re.IGNORECASE | re.DOTALL)
UNCLOSED_IMAGE_GEN_REGEX = re.compile(r'\[\s*IMAGE_GEN\s*:\s*([^\]]{10,})$', re.IGNORECASE | re.DOTALL)
FALLBACK_IMAGE_NOTE_REGEX = re.compile(
    r'\*\(System Note:[^)]*successfully attached a(?:n image| meme) of [\'"](.+?)[\'"]\)\*',
    re.IGNORECASE | re.DOTALL
)
VOICE_START_REGEX = re.compile(r'\[\s*VOICE_MSG\s*:\s*', re.IGNORECASE)
GIF_EXTRACT_REGEX = re.compile(r'\[\s*GIF\s*:\s*(.*?)\s*\]', re.IGNORECASE)
UNCLOSED_GIF_EXTRACT_REGEX = re.compile(r'\[\s*GIF\s*:\s*([^\]]{2,40})$', re.IGNORECASE)
GIF_STRIP_REGEX = re.compile(r'\[\s*GIF\s*:\s*.*?(?:\]|$)', re.IGNORECASE)
JSON_EMOJI_REGEX = re.compile(r'\{.*?\}', re.DOTALL)
EMOJI_REACT_STRIP_REGEX = re.compile(r'\[Emoji reaction:[^\n]*\]\n?', re.IGNORECASE)
IMAGE_DESC_STRIP_REGEX = re.compile(r'\[(?:Image|Attached Media|Media)\s*description[^\n]*\]\n?', re.IGNORECASE)
IMAGE_DESC_EXTRACT_REGEX = re.compile(r'\[(?:Image|Attached Media|Media)\s*description[^\:]*:\s*([^\n]+)\]', re.IGNORECASE)
INTERNAL_REACT_STRIP_REGEX = re.compile(
    r'(?:\[|\*|\b)?internally reacts? (?:to|with)[\s\S]*?(?:\]|\*|\n|$)',
    re.IGNORECASE
)
REACT_NOTE_EXTRACT_REGEX = re.compile(
    r'System Note:\s*(.+?)\s*silently reacted to .+ with (.+?)\.\s*Do not announce',
    re.IGNORECASE
)

# Detects when the LLM intentionally outputs a '[No response...]' stage note on an unprompted/side-comment turn
INTENTIONAL_NO_RESPONSE_REGEX = re.compile(
    r'(?:\[?\*?\[?no\s+response\b|\bchoosing\s+not\s+to\s+respond\b|\bsilent\s+turn\b|\bstays?\s+silent\b)',
    re.IGNORECASE
)

# Strips any saved or echoed API/System error notices (including single-asterisk, spaced, or bare parenthetical variants)
ERROR_REPLY_STRIP_REGEX = re.compile(
    r'\*?\s*\((?:API Error [^\)]+|System:\s*[^\)]+|Brain empty[^\)]*|(?:Image|Meme|Voice) generation [^\)]+)\)\s*\*?',
    re.IGNORECASE
)
ERROR_REPLY_CAPTURE_REGEX = re.compile(
    r'\*?\s*\(((?:API Error [^\)]+|System:\s*[^\)]+|Brain empty[^\)]*|(?:Image|Meme|Voice) generation [^\)]+))\)\s*\*?',
    re.IGNORECASE
)

# Strips leaked [Reactions on this message: ...] footers if an LLM ever mimics them in chat
REACTION_FOOTER_STRIP_REGEX = re.compile(
    r'\s*\[Reactions on this message:[^\]\n]*\]?',
    re.IGNORECASE
)

# Bracket emote conversion & Asterisk emote extraction (for anti-repetition tracking)
BRACKET_EMOTE_REGEX = re.compile(r'\[([a-zA-Z][a-zA-Z0-9\s,\'’\-\.~!]{1,45})\](?![\(\:])')
BARE_FILLER_UTTERANCE_REGEX = re.compile(
    r'^[\s\W]*(?:'
    r'erm+|um+|uh+|uh+[\s\-]+huh+|hmm+|hm+|ah+|oh+|eh+|meh|huh|wat|wut|'
    r'lol+|lmao+|lmfao+|rofl|k+|ok+|okay|bruh|bro|welp|oof|yikes|rip|'
    r'ikr|idk|tbh|ngl|wow|whoa|woah|well\s+anyways?|anyways?|whatever|sure|nice|cool|pretty\s+good'
    r')[\s\W]*$',
    re.IGNORECASE
)
ASTERISK_EMOTE_EXTRACT_REGEX = re.compile(r'\*([a-zA-Z][^*\n]{2,55})\*')

# Detects when a user explicitly asks bots to drop a repetitive topic or change the subject
TOPIC_CHANGE_REQUEST_REGEX = re.compile(
    r'(?:\b(?:talk|chat|speak|post|think)\s+about\s+something\s+(?:else|other\s+than|besides)\s*([^\?\.\!\n]*)'
    r'|\b(?:stop|quit|enough|done)\s+(?:talking|posting|obsessing|joking|going\s+on)\s+about\s+([^\?\.\!\n]+)'
    r'|\b(?:change\s+the\s+(?:subject|topic)|new\s+topic|move\s+on\s+from\s+([^\?\.\!\n]+))\b)',
    re.IGNORECASE
)

# Matches literal placeholder strings that LLMs sometimes copy into [MEME_GEN: scene | TOP CAPTION | BOTTOM CAPTION]
MEME_PLACEHOLDER_REGEX = re.compile(
    r'^(?:short\s+)?(?:top|bottom)?\s*(?:text|caption|punchline|setup|line|header|footer|quote)?\s*[12]?\s*$',
    re.IGNORECASE
)
MEME_PLACEHOLDER_SET = frozenset({
    "top text", "bottom text", "top caption", "bottom caption",
    "short top caption", "short bottom punchline", "bottom punchline",
    "short top text", "short bottom text", "caption 1", "caption 2",
    "text 1", "text 2", "setup", "punchline", "insert top text",
    "insert bottom text", "insert caption", "none", "n/a", "null",
    "empty", "no text", "no caption", "blank", "witty setup line",
    "witty punchline", "setup line", "punchline caption", "setup caption"
})

# Explicit user media intent detection (handles natural phrasing & typos like "generate and image of")
EXPLICIT_MEME_REQ_REGEX = re.compile(
    r'\b(generate|make|create|cook|drop|send|give|show|render|draw)\b[^\n]{0,50}\b(meme|memes|shitpost)\b'
    r'|\b(meme\s+(?:of|about|for|when|where))\b',
    re.IGNORECASE
)
IMAGE_REMIX_REQ_REGEX = re.compile(
    r'\b(?:'
    r'remix(?:\s+this|\s+it|\s+that)?|'
    r're[\s\-]?imagine(?:\s+this|\s+it|\s+that)?|'
    r'restyle(?:\s+this|\s+it|\s+that)?|'
    r'redraw\s+(?:this|it|that)|'
    r'recreate\s+(?:this|it|that)|'
    r'turn\s+(?:this|it|that)(?:\s+(?:image|pic|picture|photo|drawing|meme|art))?\s+into|'
    r'make\s+(?:this|it|that)(?:\s+(?:image|pic|picture|photo|drawing|meme|art))?\s+(?:look\s+like|into|in\s+[a-z0-9_\-]+\s+style|more\s+)|'
    r'(?:draw|paint|render|generate|do)\s+(?:this|it|that|your\s+(?:own\s+)?version)\s+(?:in|as|with|like|but)|'
    r'edit\s+(?:this|that)\s+(?:image|pic|picture|photo|drawing|meme)'
    r')\b',
    re.IGNORECASE
)
EXPLICIT_IMAGE_REQ_REGEX = re.compile(
    r'\b(generate|draw|render|make|create|show|give|send|paint|sketch|conjure|summon|snap|take|wheres|where is|still no)\b'
    r'(?:\s+(?:me|us|a|an|and|some|the|another))?[^\n]{0,50}'
    r'\b(image|pic|picture|art|artwork|photo|photograph|render|drawing|painting|portrait|selfie|loading screen|illustration|wallpaper|visual|scene)\b'
    r'|\b(image|pic|picture|portrait|drawing|painting|selfie|illustration)\s+(?:of|for|showing|with)\b'
    r'|\b(?:draw|paint|sketch)\s+(?:me\s+|us\s+)?(?:a|an|some|the)?\s*[a-z0-9]{3,}',
    re.IGNORECASE
)
USER_SUBJECT_EXTRACT_REGEX = re.compile(
    r'(?:'
    r'(?:generate|draw|render|make|create|show|give|send|paint|sketch|conjure|summon)'
    r'(?:\s+(?:me|us))?(?:\s+(?:a|an|and|the|another))?\s+'
    r'(?:image|pic|picture|art|photo|render|drawing|painting|portrait|illustration|meme)\s+(?:of|about|for|showing|with)\s+'
    r'|(?:draw|paint|sketch)\s+(?:me\s+|us\s+)?(?:a\s+|an\s+|some\s+|the\s+)?(?!(?:image|pic|picture|art|photo|render|drawing|painting|portrait|illustration|meme)\b)'
    r')(.+)$',
    re.IGNORECASE | re.DOTALL
)
BOT_IMAGE_PROMISE_REGEX = re.compile(
    r'\b(?:'
    r'i[\'’]ll\s+(?:generate|draw|sketch|paint|render|fix\s+that)|'
    r'i\s+(?:generated|drew|sketched|painted|rendered)|'
    r'one\s+(?:fresh\s+|new\s+)?(?:rendering|portrait|drawing|sketch|picture|image|scene)\s+of|'
    r'here(?:[\'’]s|\s+is)\s+(?:the|a|an|your)\s+(?:[a-z0-9_\-]+\s+){0,4}?(?:image|pic|picture|render|drawing|portrait|meme|sky|sketch|photo|scene|view|version|path|build|plate|order|fix|take|tribute|masterpiece)|'
    r'here(?:[\'’]s|\s+is)\s+your\s+(?:true|new|fixed|updated|proper|fresh|actual|real)\s+[a-z0-9_\-]+|'
    r'let\s+me\s+fix\s+that(?:\s+for\s+you|\s+with\s+a|\s+right\s+up)?|'
    r'fixed\s+that\s+for\s+you|'
    r'rebalanced\s+and\s+(?:purr[\-\s]?fected|perfected)|'
    r'coming\s+right\s+up|'
    r'sketch\s+it\s+out|'
    r'draw\s+(?:it|that|one)\s+for\s+you|'
    r'paint\s+(?:it|that|one)\s+for\s+you|'
    r'conjured\s+properly|'
    r'freshly\s+plated|'
    r'loading\s+screen\s+i\s+generated|'
    r'pull\s+it\s+out\s+of\s+the\s+aether|'
    r'give\s+you\s+one\s+that[\'’]s\s+technically\s+accurate|'
    r'let[\'’]s\s+see\s+what\s+we[\'’]re\s+working\s+with|'
    r'behold[—\-\s!]|'
    r'points\s+at\s+|'
    r'hologram\s+flickers\s+to\s+life|'
    r'look\s+at\s+(?:this|how)\s+|'
    r'see\?\s+certified'
    r')\b'
    r'|\*(?:raises\s+wand\s+dramatically|conjures\s+a\s+vision|snaps\s+a\s+photo|projects\s+a\s+hologram|sketches|draws)\*',
    re.IGNORECASE
)
EXPLICIT_VOICE_REQ_REGEX = re.compile(
    r'\b(generate|send|make|record|do|give|drop)\b[^\n]{0,45}\b(voice|audio|voice clip|voice message|voice note|speech|tts|voiceline)\b'
    r'|\b(say out loud|speak to me|talk to me|voice clip|hear your voice|say that in voice|read that out loud)\b',
    re.IGNORECASE
)
EXPLICIT_GIF_REQ_REGEX = re.compile(
    r'\b(send|post|drop|show|give)\b[^\n]{0,30}\b(gif|reaction gif|meme clip)\b',
    re.IGNORECASE
)

# High-engagement conversational hooks (used to modulate spontaneous human-like chime-ins & reactions)
TOPIC_INTEREST_CUES_REGEX = re.compile(
    r'(?:\?\s*$|\b(?:what do (?:you|yall|you guys) think|thoughts on|hot take|unpopular opinion|rate my|look at this|check this out|anyone else|who here|am i crazy|be honest)\b)',
    re.IGNORECASE
)

# Generic placeholder meme punchlines that bots must NEVER render or repeat across turns
OVERUSED_MEME_CAPTIONS = frozenset({
    "absolutely unacceptable",
    "bottom text",
    "top text",
    "top caption",
    "bottom caption",
    "short top caption",
    "short bottom punchline",
    "bottom punchline",
    "insert top text",
    "insert bottom text",
    "witty setup line",
    "witty punchline"
})

# Dynamic human-like spontaneity & relational micro-impulses (injected lightly to keep bots organic, unpredictable & lifelike)
SPONTANEOUS_MICRO_MOMENTS = (
    "React like a real person hanging out in Discord: jump straight into your point or reaction without a formulaic opening.",
    "Notice a specific, quirky detail in what was just said or shown and riff on that exact detail instead of giving a generic summary.",
    "Keep your cadence punchy and spontaneous—skip repetitive physical stage directions and let your word choice carry your personality.",
    "If the moment calls for it, playfully challenge, tease, or ask a sharp follow-up question back to the speaker like a real friend/rival in chat.",
    "Vary your rhythm: you don't need a three-part monologue every turn; a sharp, natural 1-2 sentence remark or spontaneous visual observation feels much more alive.",
    "If a joke or bit has already been done in the last 2 messages, pivot to a fresh angle or new observation instead of repeating the same gag.",
    "Express a genuine, in-the-moment mood shift (amused, skeptical, intrigued, unimpressed, or hyped) based on the exact topic being discussed.",
    "Let your evolved relationship history with the speaker (or with other bots in the room) color how warmly, competitively, or loyally you respond."
)

# Kaomoji/Emoticons to strip from TTS
TTS_KAOMOJI_STRIP_REGEX = re.compile(
    r'(?:>w<|>_<|\^w\^|\^_\^|:3|;3|OwO|UwU|owo|uwu|TwT|T_T|-_-|o_O|O_o|~+|٩\(◕‿◕｡\)۶|\(•‿•\)|\(´･ω･`\)|\\\(\^o\^\)/)',
    re.IGNORECASE
)

# Map common roleplay emotes inside [VOICE_MSG:] to official MiMo audio control tags
MIMO_AUDIO_TAG_MAP = {
    "giggle": "chuckle",
    "giggles": "chuckle",
    "snicker": "sneer",
    "snickers": "sneer",
    "chuckles": "chuckle",
    "laugh": "laugh out loud",
    "laughs": "laugh out loud",
    "cackle": "laugh out loud",
    "cackles": "laugh out loud",
    "sighs": "sigh",
    "long sigh": "let out a long sigh",
    "sighs deeply": "let out a long sigh",
    "heavy sigh": "let out a long sigh",
    "groan": "let out a long sigh",
    "groans": "let out a long sigh",
    "yawn": "let out a long sigh",
    "yawns": "let out a long sigh",
    "gasp": "inhale",
    "gasps": "inhale",
    "inhales": "inhale",
    "sniffs": "inhale",
    "deep breath": "take a deep breath",
    "takes a deep breath": "take a deep breath",
    "pause": "pauses for a moment",
    "pauses": "pauses for a moment",
    "beat": "pauses for a moment",
    "hesitates": "pauses for a moment",
    "coughs": "cough",
    "clears throat": "cough",
    "ahem": "cough",
    "scoff": "sneer",
    "scoffs": "sneer",
    "sneers": "sneer",
    "whimpers": "whimper",
    "sobs": "sob",
    "cries": "sob",
    "panting": "pant",
    "pants": "pant",
    "out of breath": "pant",
    "shiver": "voice trembling",
    "shivers": "voice trembling",
    "trembles": "voice trembling",
    "whispers": "softly",
    "mutters": "softly",
    "mumbles": "softly",
    "purr": "sigh",
    "purrs": "sigh",
    "purring": "sigh",
    "hiss": "sneer",
    "hisses": "sneer",
    "chirp": "chuckle",
    "chirps": "chuckle",
    "trill": "chuckle",
    "trills": "chuckle",
    "mew": "softly",
    "meow": "smile",
}

STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or",
    "but", "is", "are", "was", "were", "be", "been", "being", "standing", "sitting",
    "holding", "looking", "wearing", "next", "beside", "front", "background", "style",
    "shot", "view", "close", "up", "glowing", "dark", "light", "lighting", "image",
    "photo", "generated", "showing", "attached", "media", "description", "when", "that",
    "this", "from", "into", "over", "under", "bot", "said", "told", "says", "think",
    "thinks", "thought", "about", "what", "they", "them", "their", "have", "has", "had",
    "just", "like", "now", "still", "again", "more", "some", "into", "out", "really"
})

MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety cap

FALLBACK_VISION_MODELS = [
    "Qwen/Qwen2.5-VL-32B-Instruct",
    "meta-llama/Llama-3.2-90B-Vision-Instruct"
]

FALLBACK_TEXT_MODELS = [
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen2.5-72B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct-Turbo"
]