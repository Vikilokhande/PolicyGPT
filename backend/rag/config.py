import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock

RAG_LOG_PATH = Path("rag.log")
VECTOR_DB_DIR = "vector_db"
VECTOR_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "documents")
TOP_K_CANDIDATES = min(max(int(os.getenv("TOP_K_CANDIDATES", "12")), 3), 12)
TOP_K_RESULTS = max(int(os.getenv("TOP_K_RESULTS", "3")), 3)
RETRIEVAL_FALLBACK_TOP_K = max(
    int(os.getenv("RETRIEVAL_FALLBACK_TOP_K", str(TOP_K_CANDIDATES))),
    TOP_K_CANDIDATES,
)
RETRIEVAL_FALLBACK_TOP_K = min(RETRIEVAL_FALLBACK_TOP_K, 12)
RAW_VECTOR_LOG_LIMIT = 10
VECTOR_SNAPSHOT_PAGE_SIZE = max(int(os.getenv("VECTOR_SNAPSHOT_PAGE_SIZE", "1000")), 100)
MIN_VECTOR_RESULTS_TO_KEEP = max(int(os.getenv("MIN_VECTOR_RESULTS_TO_KEEP", "3")), 1)
MAX_VECTOR_RESULTS_TO_KEEP = max(
    int(os.getenv("MAX_VECTOR_RESULTS_TO_KEEP", "8")),
    MIN_VECTOR_RESULTS_TO_KEEP,
)
PRIMARY_DOCUMENT_SEARCH_K = max(
    int(os.getenv("PRIMARY_DOCUMENT_SEARCH_K", str(MAX_VECTOR_RESULTS_TO_KEEP))),
    MAX_VECTOR_RESULTS_TO_KEEP,
)
SECTION_REFINEMENT_K = max(int(os.getenv("SECTION_REFINEMENT_K", "8")), MIN_VECTOR_RESULTS_TO_KEEP)
PARAGRAPH_REFINEMENT_K = max(
    int(os.getenv("PARAGRAPH_REFINEMENT_K", "12")),
    MAX_VECTOR_RESULTS_TO_KEEP,
)
SCORE_THRESHOLD_MIN_CANDIDATES = max(int(os.getenv("SCORE_THRESHOLD_MIN_CANDIDATES", "20")), 1)
MAX_CHUNKS_PER_DOCUMENT = 6
MIN_CONTEXT_DOCUMENTS = 2
MIN_RELATIVE_RELEVANCE = 0.65
MIN_SECONDARY_DOCUMENT_RELEVANCE = 0.45
MIN_CANDIDATE_SIMILARITY = max(float(os.getenv("MIN_CANDIDATE_SIMILARITY", "0.35")), 0.25)
USER_TIER_SIMILARITY_THRESHOLD = max(float(os.getenv("USER_TIER_SIMILARITY_THRESHOLD", "0.50")), 0.0)
DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD", "0.45")), 0.0),
    1.0,
)
LEXICAL_SIMILARITY_DIVISOR = max(float(os.getenv("LEXICAL_SIMILARITY_DIVISOR", "200")), 1.0)
LEXICAL_TOP_DOCUMENTS = 8
LEXICAL_TOP_CHUNKS_PER_DOCUMENT = 12
HYBRID_LEXICAL_LIMIT = max(
    int(os.getenv("HYBRID_LEXICAL_LIMIT", str(min(RETRIEVAL_FALLBACK_TOP_K, 12)))),
    TOP_K_RESULTS,
)
HYBRID_MIN_STRONG_RESULTS = max(int(os.getenv("HYBRID_MIN_STRONG_RESULTS", str(MIN_VECTOR_RESULTS_TO_KEEP))), 1)
HYBRID_BM25_K1 = max(float(os.getenv("HYBRID_BM25_K1", "1.5")), 0.1)
HYBRID_BM25_B = min(max(float(os.getenv("HYBRID_BM25_B", "0.75")), 0.0), 1.0)
HYBRID_VECTOR_WEIGHT = min(max(float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.62")), 0.0), 1.0)
HYBRID_BM25_WEIGHT = min(max(float(os.getenv("HYBRID_BM25_WEIGHT", "0.06")), 0.0), 1.0)
HYBRID_RRF_WEIGHT = min(max(float(os.getenv("HYBRID_RRF_WEIGHT", "0.10")), 0.0), 1.0)
HYBRID_EXACT_MATCH_WEIGHT = min(max(float(os.getenv("HYBRID_EXACT_MATCH_WEIGHT", "0.10")), 0.0), 1.0)
HYBRID_POLICY_BOOST_WEIGHT = min(max(float(os.getenv("HYBRID_POLICY_BOOST_WEIGHT", "0.005")), 0.0), 1.0)
HYBRID_COMPLETENESS_WEIGHT = min(max(float(os.getenv("HYBRID_COMPLETENESS_WEIGHT", "0.02")), 0.0), 1.0)
DOCUMENT_REPEAT_PENALTY = min(max(float(os.getenv("DOCUMENT_REPEAT_PENALTY", "0.05")), 0.0), 0.2)
CONTEXT_SENTENCE_DEDUPE_THRESHOLD = min(
    max(float(os.getenv("CONTEXT_SENTENCE_DEDUPE_THRESHOLD", "0.92")), 0.75),
    0.999,
)
VECTOR_DB_LOCK = RLock()
VECTOR_CACHE_VERSION = 0
RETRIEVAL_PIPELINE_CACHE_VERSION = 11  # bumped after persisted BM25 index lifecycle, sync hardening, and reranking fixes (2026-05-07)
BM25_INDEX_PATH = Path(os.getenv("BM25_INDEX_PATH", "backend/rag/bm25_index.json")).resolve()
BM25_REBUILD_WAIT_SECONDS = max(float(os.getenv("BM25_REBUILD_WAIT_SECONDS", "15.0")), 1.0)
VECTOR_SYNC_VALIDATED = False
VECTOR_FILTERS_BROKEN = False
MANAGEMENT_ROLE_ALIASES = {"management", "admin", "hr"}
POLICY_PRIORITY_TERMS = {
    "benefits",
    "carry",
    "conveyance",
    "employee",
    "employees",
    "encash",
    "encashment",
    "expense",
    "expenses",
    "forward",
    "hr",
    "disciplinary",
    "leave",
    "limit",
    "maternity",
    "maximum",
    "minimum",
    "noncompliance",
    "security",
    "policy",
    "privilege",
    "reimbursement",
    "travel",
    "violated",
}
POLICY_PRIORITY_PHRASES = (
    "carry forward",
    "carry forward limit",
    "conveyance reimbursement",
    "disciplinary action",
    "domestic travel",
    "expense reimbursement",
    "employee policy",
    "hr policy",
    "leave policy",
    "leave carry forward",
    "leave encashment",
    "leave travel allowance",
    "leave travel concession",
    "leave without pay",
    "loss of pay",
    "maternity leave",
    "maximum leave",
    "non compliance",
    "non-compliance",
    "prior approval",
    "prior consent",
    "privilege leave",
    "purpose of",
    "security policy",
    "travel allowance",
    "travel reimbursement",
    "unused casual",
    "unused sick",
    "unused leave",
    "violated policy",
)
AUXILIARY_POLICY_TERMS = {
    "company",
    "compliance",
    "employee",
    "employees",
    "governance",
    "guidance",
    "manual",
    "organization",
    "organizations",
    "policies",
    "policy",
    "procedure",
    "procedures",
}
DOCUMENT_PRIORITY_HINTS = {
    "leave": ("leave policy", "leave_policy", "leave and holiday policy", "holiday policy"),
    "password": ("security policy", "securitypolicy", "password policy", "security", "credentials"),
    "reimbursement": ("hr policy", "leave policy", "travel", "allowance", "benefits"),
    "security": ("security policy", "securitypolicy", "password policy", "security"),
    "travel": ("hr policy", "leave policy", "travel", "allowance", "benefits"),
    "it": ("it policy", "it-policy", "technology policy", "technology", "information technology"),
    "expense": ("hr policy", "travel", "reimbursement", "benefits"),
}
PREFERRED_SECTION_TERMS = (
    "definition",
    "definitions",
    "entitlement",
    "entitlements",
    "eligibility",
    "leave type",
    "leave types",
    "policy definition",
    "policy",
    "scope",
    "purpose",
)
REDUCED_SECTION_TERMS = (
    "procedure",
    "procedures",
    "approval",
    "approval workflow",
    "workflow",
    "disclaimer",
    "appendix",
)
QUERY_EXPANSION_MAP = {
    "it": ("technology", "security", "policy", "access"),
    "leave": ("hr", "policy", "employee", "vacation", "maternity", "entitlement", "privilege", "carry", "forward"),
    "calculated": ("calculation", "pro", "rata", "date", "joins", "january", "december"),
    "vacation": ("hr", "policy", "leave", "employee"),
    "join": ("joins", "joining", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "joined": ("joins", "joining", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "joining": ("joins", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "mid": ("joins", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "midyear": ("joins", "organization", "date", "january", "december", "pro", "rata", "leave"),
    "maternity": ("hr", "policy", "leave", "employee"),
    "types": ("classification", "description", "privilege", "casual", "sick", "maternity", "paternity", "bereavement", "relocation", "loss", "pay"),
    "encash": ("leave", "policy", "encashment"),
    "encashed": ("leave", "policy", "encash", "encashment"),
    "encashment": ("leave", "policy", "encash"),
    "carry": ("leave", "policy", "forward", "limit"),
    "forward": ("leave", "policy", "carry", "limit"),
    "privilege": ("leave", "policy", "hr", "employee", "annual"),
    "purpose": ("leave", "policy", "objective", "scope"),
    "pto": ("hr", "policy", "leave"),
    "payroll": ("hr", "policy", "employee", "salary"),
    # Leave exhaustion / loss-of-pay synonyms — bridges user vocabulary to document terms
    "exhausted": ("leave", "loss", "pay", "without", "lop", "privilege", "casual", "sick", "carry"),
    "exhaust": ("leave", "loss", "pay", "without", "lop", "privilege", "casual", "sick"),
    "balance": ("leave", "privilege", "casual", "sick", "carry", "forward", "unused", "lapse"),
    "balances": ("leave", "privilege", "casual", "sick", "carry", "forward", "unused", "lapse"),
    "unused": ("leave", "lapse", "carry", "forward", "casual", "sick", "privilege"),
    "lapse": ("leave", "unused", "casual", "sick", "end", "year", "forfeit"),
    "forfeit": ("leave", "unused", "lapse", "casual", "sick"),
    "lop": ("loss", "pay", "leave", "without", "hr", "approval"),
    "unpaid": ("leave", "loss", "pay", "without", "lop", "hr"),
    "before": ("prior", "approval", "advance", "leave", "application"),
    "approval": ("prior", "leave", "manager", "line", "application", "hr"),
    "apply": ("leave", "application", "prior", "approval", "hr", "system"),
    "password": ("security", "policy", "credentials", "authentication", "access", "definition"),
    "passwords": ("security", "policy", "credentials", "authentication", "access", "definition"),
    "credential": ("security", "policy", "password", "authentication", "access"),
    "credentials": ("security", "policy", "password", "authentication", "access"),
    "security": ("security", "policy", "password", "credentials", "access"),
    "login": ("security", "policy", "password", "authentication", "access"),
    "travel": ("policy", "reimbursement", "expense", "benefits", "conveyance", "allowance"),
    "reimbursement": ("policy", "travel", "expense", "benefits", "allowance"),
    "reimburse": ("policy", "travel", "expense", "benefits", "allowance"),
    "expense": ("policy", "travel", "reimbursement", "benefits"),
    "expenses": ("policy", "travel", "reimbursement", "benefits"),
    "conveyance": ("policy", "travel", "reimbursement", "expense", "allowance"),
    "holiday": ("hr", "policy", "leave", "employee"),
    "holidays": ("hr", "policy", "leave", "employee"),
}
POLICY_DOMAIN_TERMS = {
    "hr": frozenset(
        {
            "application",
            "approval",
            "attendance",
            "balance",
            "balances",
            "casual",
            "carry",
            "consent",
            "employee",
            "employees",
            "encashment",
            "exhausted",
            "forward",
            "holiday",
            "holidays",
            "hr",
            "lapse",
            "leave",
            "lop",
            "maternity",
            "pay",
            "payroll",
            "privilege",
            "salary",
            "sick",
            "unplanned",
            "unused",
            "vacation",
        }
    ),
    "benefits": frozenset(
        {
            "allowance",
            "allowances",
            "benefit",
            "benefits",
            "conveyance",
            "expense",
            "expenses",
            "fare",
            "lta",
            "ltc",
            "reimburse",
            "reimbursed",
            "reimbursement",
            "travel",
        }
    ),
    "security": frozenset(
        {
            "access",
            "authentication",
            "credential",
            "credentials",
            "technology",
            "it",
            "login",
            "password",
            "passwords",
            "security",
        }
    ),
}
GENERIC_RELEVANCE_TERMS = {
    "according",
    "allow",
    "allowed",
    "annually",
    "annual",
    "answer",
    "approximately",
    "day",
    "days",
    "document",
    "documents",
    "follow",
    "following",
    "give",
    "given",
    # NOTE: "happen"/"happens" intentionally NOT in GENERIC_RELEVANCE_TERMS —
    # they are meaningful in policy questions like "What happens if leave is exhausted?"
    # and must not be suppressed from keyword scoring.
    "important",
    "many",
    "must",
    "need",
    "number",
    "organization",
    "page",
    "pages",
    "part",
    "per",
    "provided",
    "provide",
    "take",
    # NOTE: "purpose" intentionally NOT in GENERIC_RELEVANCE_TERMS —
    # it is a meaningful term in "purpose of the leave policy" queries
    # and must not be suppressed from scoring.
    "required",
    "section",
    "show",
    "type",
    "used",
    "what",
    "when",
    "where",
    "which",
    "who",
    "year",
    "years",
}
QUERY_STOPWORDS = {
    "according",
    "about",
    "allowed",
    "annual",
    "annually",
    "are",
    "day",
    "days",
    "does",
    "from",
    "have",
    "how",
    "important",
    "into",
    "many",
    "number",
    "only",
    "organization",
    "per",
    "provide",
    "provided",
    "section",
    "take",
    "tell",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "type",
    "used",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
    "year",
    "years",
    "your",
}
FOCUS_PHRASE_STOPWORDS = {
    "about",
    "are",
    "count",
    "does",
    "from",
    "have",
    "how",
    "into",
    "is",
    "many",
    "number",
    "only",
    "tell",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
    "your",
}
FOCUS_PHRASE_GENERIC_TERMS = {
    "allowed",
    "count",
    "day",
    "days",
    "many",
    "number",
}
RETRIEVAL_EMPTY_MESSAGE = "Answer not found in provided context"
NO_RELEVANT_INFORMATION_MESSAGE = "Answer not found in provided context"
SMALL_TALK_REDIRECT_MESSAGE = "Hello! Please ask a document-related question."
MIN_COMBINED_SCORE_THRESHOLD = min(
    max(float(os.getenv("MIN_COMBINED_SCORE_THRESHOLD", "0.25")), 0.0),
    1.0,
)
MIN_VECTOR_SIMILARITY = min(max(float(os.getenv("MIN_VECTOR_SIMILARITY", "0.42")), 0.0), 1.0)
MIN_RELEVANT_ANSWER_SCORE = min(max(float(os.getenv("MIN_RELEVANT_ANSWER_SCORE", "0.48")), 0.0), 1.0)
VECTOR_SEARCH_TIMEOUT_SECONDS = max(float(os.getenv("VECTOR_SEARCH_TIMEOUT_SECONDS", "6.0")), 0.1)
QUERY_VECTOR_TIMEOUT_SECONDS = max(float(os.getenv("QUERY_VECTOR_TIMEOUT_SECONDS", "8.0")), 0.1)
RECURSIVE_REFINEMENT_TIMEOUT_SECONDS = max(
    float(os.getenv("RECURSIVE_REFINEMENT_TIMEOUT_SECONDS", "1.0")),
    0.1,
)
CONTEXT_BUILD_TIMEOUT_SECONDS = max(
    float(os.getenv("CONTEXT_BUILD_TIMEOUT_SECONDS", "0.2")),
    0.05,
)
LEXICAL_FALLBACK_TIMEOUT_SECONDS = max(float(os.getenv("LEXICAL_FALLBACK_TIMEOUT_SECONDS", "1.0")), 0.1)
HYBRID_RECURSIVE_ENABLED = str(os.getenv("HYBRID_RECURSIVE_ENABLED", "true")).strip().lower() not in {
    "0",
    "false",
    "no",
}
LLM_MAX_RETRIES = max(int(os.getenv("LLM_MAX_RETRIES", "1")), 0)
QUERY_TIMEOUT_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(2, min(8, int(os.getenv("RAG_QUERY_WORKERS", "4"))))
)
PREPROCESSING_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(2, min(8, int(os.getenv("RAG_PREPROCESSING_WORKERS", "4"))))
)
DOCUMENT_RUNTIME_CACHE_TTL_SECONDS = max(int(os.getenv("DOCUMENT_RUNTIME_CACHE_TTL_SECONDS", "300")), 60)
VECTOR_INFO_CACHE_TTL_SECONDS = max(int(os.getenv("VECTOR_INFO_CACHE_TTL_SECONDS", "300")), 60)
ANSWER_CACHE_TTL_SECONDS = max(int(os.getenv("ANSWER_CACHE_TTL_SECONDS", "21600")), 60)
ANSWER_CACHE_MAX_ITEMS = max(int(os.getenv("ANSWER_CACHE_MAX_ITEMS", "512")), 32)
MAX_VECTOR_RESULTS = max(int(os.getenv("MAX_VECTOR_RESULTS", "8")), 1)
MAX_RERANK_CANDIDATES = max(int(os.getenv("MAX_RERANK_CANDIDATES", str(TOP_K_CANDIDATES))), TOP_K_RESULTS)
FINAL_CONTEXT_CHUNKS = max(3, min(int(os.getenv("FINAL_CONTEXT_CHUNKS", str(min(TOP_K_RESULTS, 3)))), 3))
MAX_CONTEXT_CHUNKS = FINAL_CONTEXT_CHUNKS
MIN_SEMANTIC_RELEVANCE = min(max(float(os.getenv("MIN_SEMANTIC_RELEVANCE", "0.20")), 0.0), 1.0)
NEAR_DUPLICATE_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("NEAR_DUPLICATE_SIMILARITY_THRESHOLD", "0.95")), 0.80),
    0.999,
)
DIVERSITY_MMR_LAMBDA = min(max(float(os.getenv("DIVERSITY_MMR_LAMBDA", "0.72")), 0.0), 1.0)
MIN_DIVERSE_CHUNKS = max(3, min(int(os.getenv("MIN_DIVERSE_CHUNKS", "3")), FINAL_CONTEXT_CHUNKS))
RERANKER_ENABLED = str(os.getenv("RAG_RERANKER_ENABLED", "true")).strip().lower() not in {
    "0",
    "false",
    "no",
}
RERANKER_MODEL_NAME = (
    os.getenv("RAG_RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()
    or "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RERANKER_MODEL_PATH = str(os.getenv("RAG_RERANKER_MODEL_PATH", "") or "").strip()
RERANK_STABLE_MARGIN = min(max(float(os.getenv("RERANK_STABLE_MARGIN", "0.12")), 0.01), 0.5)
SEMANTIC_CHUNK_GROUP_SIMILARITY = min(
    max(float(os.getenv("SEMANTIC_CHUNK_GROUP_SIMILARITY", "0.75")), 0.5),
    0.99,
)
REFINEMENT_SEMANTIC_SIMILARITY = min(
    max(float(os.getenv("REFINEMENT_SEMANTIC_SIMILARITY", "0.70")), 0.5),
    0.99,
)
CHUNK_MIN_MEANINGFUL_TOKENS = max(int(os.getenv("CHUNK_MIN_MEANINGFUL_TOKENS", "15")), 5)
CHUNK_MIN_SEMANTIC_DENSITY = min(
    max(float(os.getenv("CHUNK_MIN_SEMANTIC_DENSITY", "0.32")), 0.05),
    1.0,
)
RELEVANCE_DENSITY_MIN = min(
    max(float(os.getenv("RELEVANCE_DENSITY_MIN", "0.045")), 0.005),
    1.0,
)
RELEVANCE_DENSITY_RELAXED_MIN = min(
    max(float(os.getenv("RELEVANCE_DENSITY_RELAXED_MIN", "0.025")), 0.0),
    1.0,
)
STRICT_SEMANTIC_MAX_CANDIDATES = max(
    int(os.getenv("STRICT_SEMANTIC_MAX_CANDIDATES", str(min(TOP_K_CANDIDATES, 12)))),
    TOP_K_RESULTS,
)
ANSWER_TOPIC_SIMILARITY_MIN = min(
    max(float(os.getenv("ANSWER_TOPIC_SIMILARITY_MIN", "0.45")), 0.1),
    1.0,
)
RERANKER_ALLOW_DOWNLOAD = str(os.getenv("RAG_RERANKER_ALLOW_DOWNLOAD", "false")).strip().lower() in {
    "1",
    "true",
    "yes",
}
LEXICAL_FALLBACK_LIMIT = max(int(os.getenv("LEXICAL_FALLBACK_LIMIT", "20")), 1)
CONTEXT_MAX_PROMPT_TOKENS = max(int(os.getenv("CONTEXT_MAX_PROMPT_TOKENS", "3000")), 256)
CONTEXT_PREVIEW_CHARS = max(int(os.getenv("CONTEXT_PREVIEW_CHARS", "500")), 100)
RETRIEVAL_WARNING_MS = max(float(os.getenv("RETRIEVAL_WARNING_MS", "5000")), 500.0)
RETRIEVAL_TIMEOUT_SECONDS = max(float(os.getenv("RETRIEVAL_TIMEOUT_SECONDS", "3")), 1.0)
RETRIEVAL_CACHE_TTL_SECONDS = max(int(os.getenv("RETRIEVAL_CACHE_TTL_SECONDS", "300")), 30)
QUERY_RESULT_CACHE_TTL_SECONDS = max(int(os.getenv("QUERY_RESULT_CACHE_TTL_SECONDS", "300")), 30)
QUERY_RESULT_CACHE_MAX_ITEMS = max(int(os.getenv("QUERY_RESULT_CACHE_MAX_ITEMS", "256")), 32)
POLL_RESPONSE_CACHE_TTL_SECONDS = max(float(os.getenv("POLL_RESPONSE_CACHE_TTL_SECONDS", "2")), 0.5)
LLM_TIMEOUT_SECONDS = max(float(os.getenv("LLM_TIMEOUT_SECONDS", "25")), 1.0)
LLM_MAX_OUTPUT_TOKENS = max(int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "600")), 128)
# Lower temperature for strict policy grounding; higher tokens for complete answers.
LLM_TEMPERATURE = 0.1
LLM_TOP_P = 1.0

# ── Dynamic retrieval tuning ────────────────────────────────────────
# Generic / broad queries (e.g. "company mission") use fewer candidates.
DYNAMIC_TOP_K_GENERIC = min(max(int(os.getenv("DYNAMIC_TOP_K_GENERIC", "10")), 3), 12)
# Precise / numeric queries (e.g. "how many sick days") use fewer, sharper candidates.
DYNAMIC_TOP_K_PRECISE = min(max(int(os.getenv("DYNAMIC_TOP_K_PRECISE", "8")), 5), 12)
DYNAMIC_TOP_K_BROAD = min(max(int(os.getenv("DYNAMIC_TOP_K_BROAD", "12")), DYNAMIC_TOP_K_GENERIC), 12)

# ── Hybrid retrieval gate thresholds ────────────────────────────────
# Candidates must pass at least one of these gates to survive fusion.
MIN_KEYWORD_SCORE_GATE = min(max(float(os.getenv("MIN_KEYWORD_SCORE_GATE", "0.4")), 0.0), 1.0)
MIN_VECTOR_SIMILARITY_GATE = min(max(float(os.getenv("MIN_VECTOR_SIMILARITY_GATE", "0.45")), 0.0), 1.0)

# ── Grounding validation ────────────────────────────────────────────
# Minimum cosine similarity between answer and context for grounding.
GROUNDING_SEMANTIC_SIMILARITY_MIN = min(
    max(float(os.getenv("GROUNDING_SEMANTIC_SIMILARITY_MIN", "0.55")), 0.1),
    1.0,
)
MIN_KEYWORD_SCORE_THRESHOLD = min(
    max(float(os.getenv("MIN_KEYWORD_SCORE_THRESHOLD", os.getenv("MIN_KEYWORD_SCORE_GATE", "0.40"))), 0.0),
    1.0,
)
MIN_VECTOR_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("MIN_VECTOR_SIMILARITY_THRESHOLD", os.getenv("MIN_VECTOR_SIMILARITY_GATE", "0.45"))), 0.0),
    1.0,
)
MIN_KEYWORD_SCORE_GATE = MIN_KEYWORD_SCORE_THRESHOLD
MIN_VECTOR_SIMILARITY_GATE = MIN_VECTOR_SIMILARITY_THRESHOLD
SEMANTIC_DUPLICATE_THRESHOLD = min(
    max(float(os.getenv("SEMANTIC_DUPLICATE_THRESHOLD", "0.92")), 0.5),
    0.999,
)
RERANK_CROSS_ENCODER_WEIGHT = min(max(float(os.getenv("RERANK_CROSS_ENCODER_WEIGHT", "0.70")), 0.0), 1.0)
RERANK_VECTOR_WEIGHT = min(max(float(os.getenv("RERANK_VECTOR_WEIGHT", "0.20")), 0.0), 1.0)
RERANK_KEYWORD_WEIGHT = min(max(float(os.getenv("RERANK_KEYWORD_WEIGHT", "0.10")), 0.0), 1.0)
STREAM_TARGET_CHUNK_SIZE = max(int(os.getenv("STREAM_TARGET_CHUNK_SIZE", "1")), 1)
DYNAMIC_TOP_K_PRECISE = min(max(int(os.getenv("DYNAMIC_TOP_K_PRECISE", "8")), DYNAMIC_TOP_K_GENERIC), 12)
