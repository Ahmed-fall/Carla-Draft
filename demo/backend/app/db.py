"""Engine and session helpers. One SQLite file; WAL so the API can read while precompute writes."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine, select

from app.models import SCHEMA_VERSION, Meta

DEFAULT_METHODS = (  # id, name, family, rhos, sort_order; availability comes from the data
    ("vanilla", "SimLingo (vanilla)", "baseline", [1.0], 0),
    ("random_split", "Random split", "control", [0.7, 0.5, 0.35], 1),
    ("apt", "APT (pixel entropy)", "baseline", [0.7, 0.5, 0.35], 2),
    ("lofi", "LoFi (low-rank)", "baseline", [0.7, 0.5, 0.35], 3),
    ("tome", "ToMe (token merging)", "baseline", [0.7, 0.5, 0.35], 4),
    ("drivesplit", "DriveSPLIT (ours)", "ours", [0.7, 0.5, 0.35], 5),
)


def make_engine(db_path: Union[str, Path]) -> Engine:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path.as_posix()}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _record):  # every connection: WAL (readers during writes) + real foreign keys
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create missing tables, record the schema version, add the default method rows."""
    from app.models import Method

    SQLModel.metadata.create_all(engine)
    with Session(engine) as s:
        if s.get(Meta, "schema_version") is None:
            s.add(Meta(key="schema_version", value=str(SCHEMA_VERSION)))
        for mid, name, family, rhos, order in DEFAULT_METHODS:
            if s.get(Method, mid) is None:
                s.add(Method(id=mid, name=name, family=family, rhos=rhos, available=False, sort_order=order))
        s.commit()


def refresh_availability(engine: Engine) -> None:
    """A method is available when it has predictions; its rhos are the ones it has."""
    from app.models import Method, Prediction

    with Session(engine) as s:
        for m in s.exec(select(Method)).all():
            rhos = sorted({p for p in s.exec(select(Prediction.rho).where(Prediction.method == m.id)).all()},
                          reverse=True)
            m.available = bool(rhos)
            if rhos:
                m.rhos = rhos
            s.add(m)
        s.commit()
