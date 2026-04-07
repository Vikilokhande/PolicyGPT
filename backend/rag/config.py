import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import RLock

RAG_LOG_PATH = Path("rag.log")
VECTOR_DB_DIR = "vector_db"
VECTOR_COLLECTION_NAME = "docktalk_assistant"
TOP_K_CANDIDATES = 5
TOP_K_RESULTS = 5
RAW_VECTOR_LOG_LIMIT = 10
VECTOR_SNAPSHOT_PAGE_SIZE = max(int(os.getenv("VECTOR_SNAPSHOT_PAGE_SIZE", "1000")), 100)
MAX_CHUNKS_PER_DOCUMENT = 6
MIN_CONTEXT_DOCUMENTS = 2
MIN_RELATIVE_RELEVANCE = 0.65
MIN_SECONDARY_DOCUMENT_RELEVANCE = 0.45
MIN_CANDIDATE_SIMILARITY = max(float(os.getenv("MIN_CANDIDATE_SIMILARITY", "0.45")), 0.45)
USER_TIER_SIMILARITY_THRESHOLD = max(float(os.getenv("USER_TIER_SIMILARITY_THRESHOLD", "0.70")), 0.0)
DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD = min(
    max(float(os.getenv("DOCUMENT_SCOPE_HINT_SIMILARITY_THRESHOLD", "0.45")), 0.0),
    1.0,
)
LEXICAL_SIMILARITY_DIVISOR = max(float(os.getenv("LEXICAL_SIMILARITY_DIVISOR", "200")), 1.0)
LEXICAL_TOP_DOCUMENTS = 8
LEXICAL_TOP_CHUNKS_PER_DOCUMENT = 12
VECTOR_DB_LOCK = RLock()
VECTOR_CACHE_VERSION = 0
VECTOR_SYNC_VALIDATED = False
VECTOR_FILTERS_BROKEN = False
MANAGEMENT_ROLE_ALIASES = {"management", "admin", "hr"}
POLICY_PRIORITY_TERMS = {
    "employee",
    "employees",
    "hr",
    "leave",
    "maternity",
    "policy",
    "privilege",
}
POLICY_PRIORITY_PHRASES = (
    "employee policy",
    "hr policy",
    "leave policy",
    "loss of pay",
    "maternity leave",
    "privilege leave",
)
DOCUMENT_PRIORITY_HINTS = {
    "leave": ("leave policy", "leave_policy", "leave and holiday policy", "holiday policy"),
    "password": ("security policy", "securitypolicy", "password policy", "security", "credentials"),
    "security": ("security policy", "securitypolicy", "password policy", "security"),
    "it": ("it policy", "it-policy", "technology policy", "technology", "information technology"),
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
    "leave": ("hr", "policy", "employee", "vacation", "maternity", "entitlement"),
    "vacation": ("hr", "policy", "leave", "employee"),
    "maternity": ("hr", "policy", "leave", "employee"),
    "pto": ("hr", "policy", "leave"),
    "payroll": ("hr", "policy", "employee", "salary"),
    "password": ("security", "policy", "credentials", "authentication", "access", "definition"),
    "passwords": ("security", "policy", "credentials", "authentication", "access", "definition"),
    "credential": ("security", "policy", "password", "authentication", "access"),
    "credentials": ("security", "policy", "password", "authentication", "access"),
    "security": ("security", "policy", "password", "credentials", "access"),
    "login": ("security", "policy", "password", "authentication", "access"),
}
POLICY_DOMAIN_TERMS = {
    "hr": frozenset(
        {
            "attendance",
            "employee",
            "employees",
            "hr",
            "leave",
            "maternity",
            "payroll",
            "vacation",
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
    "policy",
    "provided",
    "provide",
    "purpose",
    "required",
    "rule",
    "rules",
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
    "policy",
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
RETRIEVAL_EMPTY_MESSAGE = "Answer not found in available documents."
VECTOR_SEARCH_TIMEOUT_SECONDS = max(float(os.getenv("VECTOR_SEARCH_TIMEOUT_SECONDS", "3")), 0.1)
LLM_TIMEOUT_SECONDS = max(float(os.getenv("LLM_TIMEOUT_SECONDS", "45")), 1.0)
LLM_MAX_RETRIES = max(int(os.getenv("LLM_MAX_RETRIES", "1")), 0)
QUERY_TIMEOUT_EXECUTOR = ThreadPoolExecutor(
    max_workers=max(2, min(8, int(os.getenv("RAG_QUERY_WORKERS", "4"))))
)
