"""
Django settings for the Multimodal RAG Enterprise Knowledge Agent.

Configuration follows the blueprint's "recommended stack for a weak
laptop" (Section 19): SQLite by default (swap to Postgres via
DATABASE_URL - see below), FAISS instead of a Qdrant server, and an
API-based LLM instead of a locally-served model. Every value that's
remotely deployment-specific is read from the environment rather than
hardcoded, per the blueprint's "secrets must not be committed to the
repository" acceptance gate.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def env(key, default=None, cast=str):
    value = os.environ.get(key, default)
    if value is None:
        return None
    if cast is bool:
        return str(value).lower() in ("1", "true", "yes", "on")
    return cast(value)


SECRET_KEY = env("DJANGO_SECRET_KEY", "insecure-dev-key-change-me-before-any-real-deployment")
DEBUG = env("DJANGO_DEBUG", True, cast=bool)
ALLOWED_HOSTS = [h.strip() for h in env("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "accounts",
    "documents",
    "chat",
    "governance",
    "evaluation",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "knowledge_agent.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "knowledge_agent.wsgi.application"
ASGI_APPLICATION = "knowledge_agent.asgi.application"

# --- Database ---------------------------------------------------------
# Default: SQLite (zero setup, matches the blueprint's "if your laptop
# is weak" guidance). Set DATABASE_URL (e.g.
# postgres://user:pass@localhost:5432/knowledge_agent) to use Postgres
# instead - Module 22's schema was designed to be portable across both.
DATABASE_URL = env("DATABASE_URL", "")
if DATABASE_URL:
    import dj_database_url
    DATABASES = {"default": dj_database_url.parse(DATABASE_URL, conn_max_age=600)}
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / "db.sqlite3",
        }
    }

AUTH_USER_MODEL = "accounts.User"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LOGIN_URL = "accounts:login"
LOGIN_REDIRECT_URL = "accounts:dashboard"
LOGOUT_REDIRECT_URL = "accounts:login"

LANGUAGE_CODE = "en-us"
TIME_ZONE = env("DJANGO_TIME_ZONE", "Asia/Kolkata")
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# --- RAG pipeline configuration ---------------------------------------
EMBEDDING_MODEL_NAME = env("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL_NAME = env("RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_SIZE_TOKENS = env("CHUNK_SIZE_TOKENS", 650, cast=int)
CHUNK_OVERLAP_TOKENS = env("CHUNK_OVERLAP_TOKENS", 80, cast=int)

RETRIEVAL_TOP_K = env("RETRIEVAL_TOP_K", 20, cast=int)
RERANK_TOP_K = env("RERANK_TOP_K", 5, cast=int)

# LLM_PROVIDER: "anthropic" | "openai" | "none" (default; see
# rag_core/llm_client.py's NoOpProvider for what "none" means in practice).
LLM_PROVIDER = env("LLM_PROVIDER", "none")
ANTHROPIC_API_KEY = env("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = env("ANTHROPIC_MODEL", "claude-sonnet-5")
OPENAI_API_KEY = env("OPENAI_API_KEY", "")
OPENAI_MODEL = env("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_API_KEY = env("GEMINI_API_KEY", "")
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-2.5-flash")

# --- File upload limits -------------------------------------------------
DATA_UPLOAD_MAX_MEMORY_SIZE = 30 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 30 * 1024 * 1024

# --- Logging: everything the pipeline logs is visible on the console,
# which is what you want when narrating a live demo. -------------------
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": "INFO"},
    "loggers": {
        "django": {"handlers": ["console"], "level": "WARNING", "propagate": False},
        "rag_core": {"handlers": ["console"], "level": "INFO", "propagate": False},
    },
}
