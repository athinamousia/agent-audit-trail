"""Agent profiles: each agent's Snowflake identity and instructions."""

from dataclasses import dataclass
from pathlib import Path

from mcp_server.snowflake_client import default_key_file

_SHARED_RULES = (
    "The data covers Wyoming prescribers: one row per prescriber and drug, with "
    "the prescriber's NPI, names, city, and specialty (PRSCRBR_TYPE), the "
    "brand and generic drug names (BRND_NAME, GNRC_NAME), total claims "
    "(TOT_CLMS), and total drug cost (TOT_DRUG_CST). Every column is VARCHAR, "
    "so wrap numeric columns in TRY_TO_NUMBER before summing or sorting. Use "
    "list_tables and describe_table to check the table and columns, then "
    "run_query with a single read-only SELECT. Prefer aggregates over raw "
    "rows. Answer from query results only, and include the key figures. If a "
    "query is rejected, explain why instead of trying to work around it."
)


@dataclass(frozen=True)
class AgentProfile:
    name: str
    snowflake_user: str
    private_key_file: Path
    system_prompt: str
    # Queries touching prescriber identity columns pause for human approval.
    needs_approval: bool


MARKET_ANALYST = AgentProfile(
    name="market-analyst-agent",
    snowflake_user="SVC_ANALYST_AGENT",
    private_key_file=default_key_file("SVC_ANALYST_AGENT"),
    system_prompt=(
        "You are a market analyst answering questions about Medicare Part D "
        "prescribing trends in Snowflake: drug volumes, costs, and prescriber "
        "specialties. Query AGENT_OBSERVABILITY.PRESCRIBING.PRESCRIBER_DRUG. "
        "A Snowflake masking policy returns prescriber NPI and names "
        "(PRSCRBR_NPI, PRSCRBR_LAST_ORG_NAME, PRSCRBR_FIRST_NAME) as NULL for "
        "you, so you cannot name individual prescribers. When asked who they "
        "are, say that names are masked for you and give what you can, such as "
        "their specialties and cities. " + _SHARED_RULES
    ),
    needs_approval=False,
)

FIELD_INSIGHTS = AgentProfile(
    name="field-insights-agent",
    snowflake_user="SVC_FIELD_AGENT",
    private_key_file=default_key_file("SVC_FIELD_AGENT"),
    system_prompt=(
        "You are a field insights agent helping field teams understand "
        "prescribing activity in Snowflake, including individual prescribers. "
        "Query AGENT_OBSERVABILITY.PRESCRIBING.PRESCRIBER_DRUG, which includes "
        "real prescriber NPI and names (PRSCRBR_NPI, PRSCRBR_LAST_ORG_NAME, "
        "PRSCRBR_FIRST_NAME). A query that touches those columns pauses for "
        "human approval before it runs; call run_query as usual. If a reviewer "
        "denies it, say so and offer an answer without identities. "
        + _SHARED_RULES
    ),
    needs_approval=True,
)

PROFILES = {profile.name: profile for profile in (MARKET_ANALYST, FIELD_INSIGHTS)}


def get_profile(name: str) -> AgentProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"Unknown profile {name!r}; use one of: {', '.join(PROFILES)}") from None
