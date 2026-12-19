import ast

# Use stdlib ast.parse() for static syntax checks (< 0.1ms) instead of exec()
# so untrusted generated Python never runs inside the API or data pipeline.
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SQLResponse(BaseModel):
    """Strict JSON output contract for the SQL Copilot skill."""

    model_config = ConfigDict(extra="forbid")

    sql: str = Field(
        ...,
        description="Executable SQL query answering the user's request.",
    )
    tables_used: list[str] = Field(
        default_factory=list,
        description="Table names referenced in the SQL query.",
    )
    is_read_only: bool = Field(
        ...,
        description="True if the query only reads data (SELECT/WITH/EXPLAIN), False otherwise.",
    )

    @field_validator("tables_used")
    @classmethod
    def normalize_tables_used(cls, value: list[str]) -> list[str]:
        """Strip whitespace, drop empty names, and deduplicate while preserving order."""
        return list(dict.fromkeys(table.strip() for table in value if table.strip()))

    @field_validator("sql")
    @classmethod
    def validate_sql_not_empty(cls, value: str) -> str:
        """Ensure the generated SQL string is not empty or whitespace-only."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SQL query must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def validate_read_only_consistency(self) -> "SQLResponse":
        """Reject self-contradictory SQL marked read-only when it writes or chains statements."""
        if self.is_read_only:
            # Lazy import avoids top-level circular dependency with backend.core.guardrails.
            from backend.core.guardrails import (
                find_forbidden_sql_keyword,
                split_sql_statements,
            )

            if find_forbidden_sql_keyword(self.sql) is not None:
                raise ValueError("SQL marked as is_read_only=True contains write/DDL keywords.")
            if len(split_sql_statements(self.sql)) != 1:
                raise ValueError("SQL marked as is_read_only=True must be a single statement.")
        return self


class PythonResponse(BaseModel):
    """Strict JSON output contract for the Python Code Copilot skill."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        ...,
        description="Self-contained, syntactically valid Python code.",
    )
    summary: str = Field(
        default="",
        description="Optional short 1-2 sentence explanation of what the code does.",
    )

    @field_validator("summary")
    @classmethod
    def normalize_summary(cls, value: str) -> str:
        """Trim surrounding whitespace while allowing empty summaries."""
        return value.strip()

    @field_validator("code")
    @classmethod
    def validate_code_ast(cls, value: str) -> str:
        """Ensure Python code is non-empty and parses cleanly with ast.parse()."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Python code must not be empty.")
        try:
            # Parse AST without executing code to fail fast on SyntaxError.
            ast.parse(cleaned)
        except SyntaxError as exc:
            raise ValueError(f"Invalid Python syntax: {exc.msg} (line {exc.lineno})") from exc
        return cleaned
