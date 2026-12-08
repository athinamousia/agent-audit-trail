import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "src"))

from mcp_server import snowflake_client  # noqa: E402

TABLE = "PRESCRIBING.PRESCRIBER_DRUG"
COUNTS = (
    "COUNT(*), COUNT(PRSCRBR_NPI), COUNT(PRSCRBR_LAST_ORG_NAME), COUNT(PRSCRBR_FIRST_NAME)"
)
UNMASKED_ROLES = ("ACCOUNTADMIN", "FIELD_AGENT_ROLE")
MASKED_ROLES = ("ANALYST_AGENT_ROLE", "HUMAN_ANALYST_ROLE", "PUBLIC")


def admin_connection(trace_id: str):
    """Connect as the .env user with ACCOUNTADMIN, tagged for the audit trail."""
    user = os.environ.get("SNOWFLAKE_USER")
    if not os.environ.get("SNOWFLAKE_ACCOUNT") or not user:
        raise unittest.SkipTest("Set SNOWFLAKE_ACCOUNT and SNOWFLAKE_USER")
    key_path = os.environ.get("SNOWFLAKE_PRIVATE_KEY_PATH")
    password = os.environ.get("SNOWFLAKE_PASSWORD")
    options: dict[str, Any] = {
        "account": os.environ["SNOWFLAKE_ACCOUNT"],
        "user": user,
        "role": "ACCOUNTADMIN",
        "warehouse": snowflake_client.WAREHOUSE,
        "database": snowflake_client.DATABASE,
        "authenticator": os.environ.get("SNOWFLAKE_AUTHENTICATOR")
        or ("snowflake_jwt" if key_path else "snowflake"),
        "login_timeout": 30,
        "network_timeout": 120,
        "session_parameters": {
            "QUERY_TAG": json.dumps(
                {"agent": "masking_integration_test", "trace_id": trace_id},
                separators=(",", ":"),
            )
        },
    }
    if key_path:
        options["private_key_file"] = key_path
        if os.environ.get("SNOWFLAKE_PRIVATE_KEY_PASSPHRASE"):
            options["private_key_file_pwd"] = os.environ["SNOWFLAKE_PRIVATE_KEY_PASSPHRASE"]
    elif password:
        options["password"] = password
    return snowflake_client.snowflake.connector.connect(**options)


@unittest.skipUnless(
    os.environ.get("RUN_SNOWFLAKE_INTEGRATION") == "1",
    "Set RUN_SNOWFLAKE_INTEGRATION=1 to run live Snowflake tests",
)
class SnowflakeMaskingIntegrationTests(unittest.TestCase):
    """The masking policy on the raw table is the only control on identity columns."""

    @classmethod
    def setUpClass(cls):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        cls.trace_id = str(uuid4())
        with admin_connection(cls.trace_id) as connection:
            cursor = connection.cursor()
            cursor.execute("SELECT CURRENT_ROLE()")
            assert cursor.fetchone()[0] == "ACCOUNTADMIN"
            cursor.execute(f"SELECT {COUNTS} FROM {TABLE}")
            cls.raw = cursor.fetchone()
            cls.by_role = {}
            for role in (*UNMASKED_ROLES, *MASKED_ROLES):
                cursor.execute(
                    f"EXECUTE USING POLICY_CONTEXT(CURRENT_ROLE => '{role}') "
                    f"AS SELECT {COUNTS} FROM {TABLE}"
                )
                cls.by_role[role] = cursor.fetchone()

    def setUp(self):
        self.assertGreater(self.raw[0], 0, "The prescribing table must contain rows")
        for count in self.raw[1:]:
            self.assertEqual(count, self.raw[0], "Each identity column must be fully populated")

    def test_policy_reveals_identities_only_to_admin_and_field_insights(self):
        for role in UNMASKED_ROLES:
            with self.subTest(role=role):
                self.assertEqual(self.by_role[role], self.raw)
        for role in MASKED_ROLES:
            with self.subTest(role=role):
                self.assertEqual(self.by_role[role], (self.raw[0], 0, 0, 0))

    def test_each_agent_login_gets_what_the_policy_says(self):
        # Real logins also check grants: each agent can read the table, and no
        # other access path gives the analyst unmasked values.
        for name, role in (
            ("market-analyst-agent", "ANALYST_AGENT_ROLE"),
            ("field-insights-agent", "FIELD_AGENT_ROLE"),
        ):
            agent = snowflake_client.AGENTS[name]
            with self.subTest(agent=name):
                with snowflake_client.connect(agent, self.trace_id, "masking_integration_test") as connection:
                    cursor = connection.cursor()
                    cursor.execute("SELECT CURRENT_USER(), CURRENT_ROLE()")
                    self.assertEqual(cursor.fetchone(), (agent.user, role))
                    cursor.execute(f"SELECT {COUNTS} FROM {TABLE}")
                    self.assertEqual(cursor.fetchone(), self.by_role[role])


if __name__ == "__main__":
    unittest.main()
