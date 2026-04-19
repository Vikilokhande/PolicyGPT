import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock

RAG_LOG_PATH = Path("rag.log")
VECTOR_DB_DIR = "vector_db"
VECTOR_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "documents")
TOP_K_CANDIDATES = 20   # fetch enough candidates to survive domain/dedup/relevance filter chain
TOP_K_RESULTS = 5
RAW_VECTOR_LOG_LIMIT = 10
VECTOR_SNAPSHOT_PAGE_SIZE = max(int(os.getenv("VECTOR_SNAPSHOT_PAGE_SIZE", "1000")), 100)
MIN_VECTOR_RESULTS_TO_KEEP = max(int(os.getenv("MIN_VECTOR_RESULTS_TO_KEEP", "3")), 1)
MAX_VECTOR_RESULTS_TO_KEEP = max(
    int(os.getenv("MAX_VECTOR_RESULTS_TO_KEEP", "5")),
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
VECTOR_DB_LOCK = RLock()
VECTOR_CACHE_VERSION = 0
RETRIEVAL_PIPELINE_CACHE_VERSION = 5  # bumped after leave-policy scoring fixes (2026-04-15)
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
    "leave",
    "limit",
    "maternity",
    "maximum",
    "minimum",
    "policy",
    "privilege",
    "reimbursement",
    "travel",
}
POLICY_PRIORITY_PHRASES = (
    "carry forward",
    "carry forward limit",
    "conveyance reimbursement",
    "domestic travel",
    "expense reimbursement",
    "employee policy",
    "hr policy",
    "leave policy",
    "leave carry forward",
    "leave encashment",
    "leave travel allowance",
    "leave travel concession",
    "loss of pay",
    "maternity leave",
    "maximum leave",
    "privilege leave",
    "purpose of",
    "travel allowance",
    "travel reimbursement",
)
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
    "vacation": ("hr", "policy", "leave", "employee"),
    "maternity": ("hr", "policy", "leave", "employee"),
    "encash": ("leave", "policy", "encashment"),
    "encashed": ("leave", "policy", "encash", "encashment"),
    "encashment": ("leave", "policy", "encash"),
    "carry": ("leave", "policy", "forward", "limit"),
    "forward": ("leave", "policy", "carry", "limit"),
    "privilege": ("leave", "policy", "hr", "employee", "annual"),
    "purpose": ("leave", "policy", "objective", "scope"),
    "pto": ("hr", "policy", "leave"),
    "payroll": ("hr", "policy", "employee", "salary"),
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
            "attendance",
            "carry",
            "employee",
            "employees",
            "forward",
            "holiday",
            "holidays",
            "hr",
            "leave",
            "maternity",
            "payroll",
            "privilege",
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
    "happen",
    "happens",
    "many",
    "must",
    "need",
    "number",
    "page",
    "pages",
    "part",
    "per",
    "provided",
    "provide",
    # NOTE: "purpose" intentionally NOT in GENERIC_RELEVANCE_TERMS —
    # it is a meaningful term in "purpose of the leave policy" queries
    # and must not be suppressed from scoring.
    "required",
    "section",
    "show",
    "what",
    "when",
    "where",
    "which",
    "who",
    "year",
    "years",
}
QUERY_STOPWORDS = {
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
    "into",
    "many",
    "number",
    "only",
    "per",
    "provide",
    "provided",
    "section",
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
RETRIEVAL_EMPTY_MESSAGE = "I could not find relevant information in the available documents to answer this question."
NO_RELEVANT_INFORMATION_MESSAGE = "No relevant information found in your documents."
SMALL_TALK_REDIRECT_MESSAGE = "Hello! Please ask a document-related question."
MIN_COMBINED_SCORE_THRESHOLD = min(
    max(float(os.getenv("MIN_COMBINED_SCORE_THRESHOLD", "0.35")), 0.0),
    1.0,
)
VECTOR_SEARCH_TIMEOUT_SECONDS = max(float(os.getenv("VECTOR_SEARCH_TIMEOUT_SECONDS", "8.0")), 0.1)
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
MAX_VECTOR_RESULTS = max(int(os.getenv("MAX_VECTOR_RESULTS", "5")), 1)
MAX_RERANK_CANDIDATES = max(int(os.getenv("MAX_RERANK_CANDIDATES", "10")), 1)
MAX_CONTEXT_CHUNKS = max(int(os.getenv("MAX_CONTEXT_CHUNKS", "4")), 1)
LEXICAL_FALLBACK_LIMIT = max(int(os.getenv("LEXICAL_FALLBACK_LIMIT", "20")), 1)
CONTEXT_MAX_PROMPT_TOKENS = max(int(os.getenv("CONTEXT_MAX_PROMPT_TOKENS", "1200")), 256)
CONTEXT_PREVIEW_CHARS = max(int(os.getenv("CONTEXT_PREVIEW_CHARS", "300")), 100)
RETRIEVAL_WARNING_MS = max(float(os.getenv("RETRIEVAL_WARNING_MS", "3000")), 500.0)
RETRIEVAL_TIMEOUT_SECONDS = max(float(os.getenv("RETRIEVAL_TIMEOUT_SECONDS", "3")), 1.0)
RETRIEVAL_CACHE_TTL_SECONDS = max(int(os.getenv("RETRIEVAL_CACHE_TTL_SECONDS", "300")), 30)
QUERY_RESULT_CACHE_TTL_SECONDS = max(int(os.getenv("QUERY_RESULT_CACHE_TTL_SECONDS", "300")), 30)
QUERY_RESULT_CACHE_MAX_ITEMS = max(int(os.getenv("QUERY_RESULT_CACHE_MAX_ITEMS", "256")), 32)
POLL_RESPONSE_CACHE_TTL_SECONDS = max(float(os.getenv("POLL_RESPONSE_CACHE_TTL_SECONDS", "2")), 0.5)
LLM_TIMEOUT_SECONDS = max(float(os.getenv("LLM_TIMEOUT_SECONDS", "25")), 1.0)
LLM_MAX_OUTPUT_TOKENS = max(int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "500")), 128)
# Enforce deterministic generation for cross-user consistency.
LLM_TEMPERATURE = 0.0
LLM_TOP_P = 1.0
