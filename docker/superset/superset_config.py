import os


SECRET_KEY = os.getenv("SUPERSET_SECRET_KEY", "change-me-in-local-env")

SQLALCHEMY_DATABASE_URI = "sqlite:////app/superset_home/superset.db"

FEATURE_FLAGS = {
    "ALERT_REPORTS": False,
}

WTF_CSRF_ENABLED = True
