"""Refresh the Snowflake prescribing table from the CMS public API."""

import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from snowflake.snowpark import Session
from snowflake.snowpark.types import StringType, StructField, StructType
from urllib3.exceptions import ReadTimeoutError
from urllib3.util.retry import Retry

API_URL = (
    "https://data.cms.gov/data-api/v1/dataset/"
    "9552739e-3d05-4c1b-8eff-ecabf391e2e5/data"
)
PAGE_SIZE = 5000
BODY_READ_RETRIES = 3
WAREHOUSE = "AGENT_WH"
DATABASE = "AGENT_OBSERVABILITY"
SCHEMA = "PRESCRIBING"
TABLE_NAME = "PRESCRIBER_DRUG"
TARGET = f'"{DATABASE}"."{SCHEMA}"."{TABLE_NAME}"'
0 = fr/ozenset(
    {"PRSCRBR_NPI", "PRSCRBR_LAST_ORG_NAME", "PRSCRBR_FIRST_NAME"}
)
MASKING_POLICY = f'"{DATABASE}"."{SCHEMA}"."PRESCRIBER_IDENTITY_MASK"'
SENSITIVITY_TAG = f'"{DATABASE}"."{SCHEMA}"."PRESCRIBER_SENSITIVITY"'
LOGGER = logging.getLogger(__name__)

Row = dict[str, str | None]


def fetch_pages(session: requests.Session) -> Iterator[list[Row]]:
    offset = 0
    while True:
        attempt = 0
        while True:
            try:
                response = session.get(
                    API_URL,
                    params={
                        "size": PAGE_SIZE,
                        "offset": offset,
                        "filter[Prscrbr_State_Abrvtn]": "WY",
                    },
                    timeout=(15, 120),
                )
                break
            except requests.ConnectionError as exc:
                if (
                    not exc.args
                    or not isinstance(exc.args[0], ReadTimeoutError)
                    or attempt >= BODY_READ_RETRIES
                ):
                    raise
                delay = 2**attempt
                attempt += 1
                LOGGER.warning(
                    "CMS response timed out at offset %s; retry %s/%s in %s seconds",
                    offset,
                    attempt,
                    BODY_READ_RETRIES,
                    delay,
                )
                time.sleep(delay)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON array at offset {offset}")
        if not payload:
            return
        if len(payload) > PAGE_SIZE:
            raise ValueError(f"API exceeded the page size at offset {offset}")
        page: list[Row] = []
        for item in payload:
            if not isinstance(item, dict) or not item:
                raise ValueError(f"Expected a nonempty object at offset {offset}")
            row: Row = {}
            for key, value in item.items():
                if not isinstance(key, str) or not (
                    value is None or isinstance(value, str)
                ):
                    raise ValueError(f"Unexpected field type at offset {offset}")
                row[key] = value
            if row.get("Prscrbr_State_Abrvtn") != "WY":
                raise ValueError(f"CMS returned a non-Wyoming row at offset {offset}")
            page.append(row)
        yield page
        offset += len(page)


def quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def load_data(snowpark: Session, session: requests.Session) -> int:
    staging = (
        f'"{DATABASE}"."{SCHEMA}".'
        f'"{TABLE_NAME}_LOAD_{uuid4().hex.upper()}"'
    )
    columns: tuple[str, ...] = ()
    schema = StructType()
    total = 0
    for page in fetch_pages(session):
        if not columns:
            columns = tuple(page[0])
            normalized = [column.upper() for column in columns]
            if len(set(normalized)) != len(normalized):
                raise ValueError("CMS column names collide when uppercased")
            missing = IDENTITY_COLUMNS.difference(normalized)
            if missing:
                raise ValueError(f"CMS identity columns missing: {sorted(missing)}")
            schema = StructType(
                [
                    StructField(quote_identifier(column), StringType(), nullable=True)
                    for column in normalized
                ]
            )
        expected = set(columns)
        if any(set(row) != expected for row in page):
            raise ValueError(f"CMS fields changed after {total} rows")
        dataframe = snowpark.create_dataframe(
            [tuple(row[column] for column in columns) for row in page], schema=schema
        )
        dataframe.write.save_as_table(
            staging,
            mode="errorifexists" if total == 0 else "append",
            table_type="temporary",
            column_order="name",
        )
        total += len(page)
        LOGGER.info("Loaded %s rows into the temporary table", f"{total:,}")

    if total == 0:
        raise ValueError("CMS returned no rows; the destination was not replaced")
    if snowpark.table(staging).count() != total:
        raise RuntimeError(f"Snowflake row count does not match {total}")
    definitions = ", ".join(
        f"{quote_identifier(column.upper())} VARCHAR"
        + (
            f" WITH MASKING POLICY {MASKING_POLICY} "
            f"WITH TAG ({SENSITIVITY_TAG} = 'SENSITIVE')"
            if column.upper() in IDENTITY_COLUMNS
            else ""
        )
        for column in columns
    )
    snowpark.sql(
        f"CREATE OR REPLACE TABLE {TARGET} ({definitions}) COPY GRANTS "
        f"AS SELECT * FROM {staging}"
    ).collect()
    return total


def connect() -> Session:
    account = os.environ.get("SNOWFLAKE_ACCOUNT")
    user = os.environ.get("SNOWFLAKE_USER")
    password = os.environ.get("SNOWFLAKE_PASSWORD")
    private_key_path = os.environ.get("SNOWFLAKE_PRIVATE_KEY_PATH")
    authenticator = os.environ.get("SNOWFLAKE_AUTHENTICATOR") or (
        "snowflake_jwt" if private_key_path else "snowflake"
    )
    if not account or not user:
        raise ValueError("Set SNOWFLAKE_ACCOUNT and SNOWFLAKE_USER")
    if authenticator == "snowflake" and not password:
        raise ValueError(
            "Set SNOWFLAKE_PASSWORD, SNOWFLAKE_PRIVATE_KEY_PATH, "
            "or SNOWFLAKE_AUTHENTICATOR=externalbrowser"
        )
    config = {
        "account": account,
        "user": user,
        "authenticator": authenticator,
        "warehouse": WAREHOUSE,
        "database": DATABASE,
        "schema": SCHEMA,
    }
    if private_key_path:
        if not Path(private_key_path).is_file():
            raise ValueError(f"Private key file not found: {private_key_path}")
        config["private_key_file"] = private_key_path
        key_passphrase = os.environ.get("SNOWFLAKE_PRIVATE_KEY_PASSPHRASE")
        if key_passphrase:
            config["private_key_file_pwd"] = key_passphrase
    elif password:
        config["password"] = password
    role = os.environ.get("SNOWFLAKE_ROLE")
    if role:
        config["role"] = role
    return Session.builder.configs(config).create()


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    retries = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retries))
        with connect() as snowpark:
            total = load_data(snowpark, session)
    LOGGER.info("Refreshed %s with %s rows", TARGET, f"{total:,}")


if __name__ == "__main__":
    main()