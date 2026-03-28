from __future__ import annotations

import os
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


def mysql_engine_from_env() -> Engine:
    host = os.getenv("MYSQL_HOST", "localhost")
    port = int(os.getenv("MYSQL_PORT", "3306"))
    user = os.getenv("MYSQL_USER", "root")
    password = os.getenv("MYSQL_PASSWORD", "")
    db_name = os.getenv("MYSQL_DB", "mlops")
    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}"
    return create_engine(url, pool_pre_ping=True, pool_recycle=3600)
