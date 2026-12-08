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


@unittest.skipUnless(
    os.environ.get("RUN_SNOWFLAKE_INTEGRATION") == "1",
    "Set RUN_SNOWFLAKE_INTEGRATION=1 to run live Snowflake tests",
)
class SnowflakeMaskingIntegrationTests(unittest.TestCase):
    def test_analyst_sees_masked_values_and_accountadmin_sees_originals(self):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        account = os.environ.get("SNOWFLAKE_ACCOUNT")
        user = os.environ.get("SNOWFLAKE_USER")
        self.assertTrue(account, "Set SNOWFLAKE_ACCOUNT")
        self.assertTrue(user, "Set SNOWFLAKE_USER for an ACCOUNTADMIN user")
        key_path = os.environ.get("SNOWFLAKE_PRIVATE_KEY_PATH")
        password = os.environ.get("SNOWFLAKE_PASSWORD")
        authenticator = os.environ.get("SNOWFLAKE_AUTHENTICATOR") or (
            "snowflake_jwt" if key_path else "snowflake"
        )
        options: dict[str, Any] = {
            "account": account,
            "user": user,
            "role": "ACCOUNTADMIN",
            "warehouse": snowflake_client.WAREHOUSE,
            "database": snowflake_client.DATABASE,
            "authenticator": authenticator,
            "login_timeout": 30,
            "network_timeout": 120,
        }
        if key_path:
            options["private_key_file"] = key_path
            passphrase = os.environ.get("SNOWFLAKE_PRIVATE_KEY_PASSPHRASE")
            if passphrase:
                options["private_key_file_pwd"] = passphrase
        elif password:
            options["password"] = password

        trace_id = str(uuid4())
        options["session_parameters"] = {
            "QUERY_TAG": json.dumps(
                {"agent": "masking_integration_test", "trace_id": trace_id},
                separators=(",", ":"),
            )
        }
        counts = (
            "COUNT(*), COUNT(PRSCRBR_NPI), COUNT(PRSCRBR_LAST_ORG_NAME), "
            "COUNT(PRSCRBR_FIRST_NAME)"
        )
        with snowflake_client.snowflake.connector.connect(**options) as connection:
            cursor = connection.cursor()
            cursor.execute("SELECT CURRENT_ROLE()")
            self.assertEqual(cursor.fetchone()[0], "ACCOUNTADMIN")
            cursor.execute(f"SELECT {counts} FROM PRESCRIBING.PRESCRIBER_DRUG")
            raw = cursor.fetchone()

        analyst = snowflake_client.AGENTS["analyst_agent"]
        with snowflake_client.connect(analyst, trace_id, "masking_integration_test") as connection:
            cursor = connection.cursor()
            cursor.execute("SELECT CURRENT_USER(), CURRENT_ROLE()")
            self.assertEqual(cursor.fetchone(), (analyst.user, analyst.role))
            cursor.execute(f"SELECT {counts} FROM PRESCRIBING.PRESCRIBER_DRUG_MASKED")
            masked = cursor.fetchone()

        self.assertGreater(raw[0], 0, "The prescribing table must contain rows")
        for count in raw[1:]:
            self.assertGreater(count, 0, "Each identity column must have non-NULL data")
        self.assertEqual(masked[0], raw[0])
        self.assertEqual(masked[1:], (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
