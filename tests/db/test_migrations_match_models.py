"""The app's models and the migrated database have to describe the same tables."""

from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine

from fairline.db.models import Base

MIGRATIONS = Path(__file__).parents[2] / "alembic"


def _expected_to_match(obj, name, kind, reflected, compare_to) -> bool:
    # the last migration leaves this column behind so no customer id is lost
    return name != "stripe_customer_id"


def test_migrations_build_the_tables_the_models_describe(tmp_path, monkeypatch):
    database = tmp_path / "migrated.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database}")
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS))
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database}")
    with engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"include_object": _expected_to_match}
        )
        differences = compare_metadata(context, Base.metadata)
    engine.dispose()

    assert differences == []
