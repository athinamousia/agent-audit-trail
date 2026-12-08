import unittest
from unittest.mock import MagicMock, patch

import requests
from urllib3.exceptions import ReadTimeoutError

from data.load_cms_data import MASKING_POLICY, SENSITIVITY_TAG, TARGET, fetch_pages, load_data

IDENTITY_ROW = {
    "Prscrbr_NPI": "001",
    "Prscrbr_Last_Org_Name": "Example",
    "Prscrbr_First_Name": "Person",
}


def mock_session(*payloads):
    session = MagicMock()
    session.get.side_effect = [
        MagicMock(json=MagicMock(return_value=payload)) for payload in payloads
    ]
    return session


class PaginationTests(unittest.TestCase):
    def test_requests_5000_and_continues_after_short_page(self):
        row1 = {"a": "1", "Prscrbr_State_Abrvtn": "WY"}
        row2 = {"a": "2", "Prscrbr_State_Abrvtn": "WY"}
        session = mock_session([row1], [row2], [])
        self.assertEqual(list(fetch_pages(session)), [[row1], [row2]])
        self.assertEqual(
            [call.kwargs["params"] for call in session.get.call_args_list],
            [
                {"size": 5000, "offset": 0, "filter[Prscrbr_State_Abrvtn]": "WY"},
                {"size": 5000, "offset": 1, "filter[Prscrbr_State_Abrvtn]": "WY"},
                {"size": 5000, "offset": 2, "filter[Prscrbr_State_Abrvtn]": "WY"},
            ],
        )

    def test_full_page_advances_offset_by_5000(self):
        session = mock_session([{"Prscrbr_State_Abrvtn": "WY"}] * 5000, [])
        pages = list(fetch_pages(session))
        self.assertEqual(len(pages[0]), 5000)
        self.assertEqual(session.get.call_args.kwargs["params"]["offset"], 5000)

    def test_rejects_malformed_payloads(self):
        for payload in ({"error": "failed"}, [None], [{"a": 42}], [{}]):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                list(fetch_pages(mock_session(payload)))

    def test_rejects_rows_outside_wyoming_or_missing_state(self):
        for row in ({"Prscrbr_State_Abrvtn": "CA"}, {"id": "1"}):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "non-Wyoming"):
                list(fetch_pages(mock_session([row])))

    def test_http_failure_propagates(self):
        session = MagicMock()
        response = MagicMock()
        response.raise_for_status.side_effect = requests.HTTPError("server error")
        session.get.return_value = response
        with self.assertRaises(requests.HTTPError):
            list(fetch_pages(session))

    @patch("time.sleep")
    def test_retries_response_body_timeout_at_same_offset(self, sleep):
        row1 = {"Prscrbr_State_Abrvtn": "WY", "id": "1"}
        row2 = {"Prscrbr_State_Abrvtn": "WY", "id": "2"}
        session = mock_session([row1], [row2], [])
        responses = list(session.get.side_effect)
        timeout = requests.ConnectionError(ReadTimeoutError(None, "/", "Read timed out"))
        session.get.side_effect = [responses[0], timeout, responses[1], responses[2]]

        self.assertEqual(list(fetch_pages(session)), [[row1], [row2]])
        self.assertEqual(
            [call.kwargs["params"]["offset"] for call in session.get.call_args_list],
            [0, 1, 1, 2],
        )
        sleep.assert_called_once_with(1)

    @patch("time.sleep")
    def test_retries_timeout_wrapped_by_requests_response_reader(self, sleep):
        failed = requests.Response()
        failed.status_code = 200
        failed.raw = MagicMock()
        failed.raw.stream.side_effect = ReadTimeoutError(None, "/", "Read timed out")
        success = requests.Response()
        success.status_code = 200
        success._content = b'[{"Prscrbr_State_Abrvtn":"WY"}]'
        empty = requests.Response()
        empty.status_code = 200
        empty._content = b'[]'
        adapter = requests.adapters.HTTPAdapter()
        adapter.send = MagicMock(side_effect=[failed, success, empty])
        with requests.Session() as session:
            session.mount("https://", adapter)
            self.assertEqual(list(fetch_pages(session)), [[{"Prscrbr_State_Abrvtn": "WY"}]])
        self.assertEqual(adapter.send.call_count, 3)
        sleep.assert_called_once_with(1)

    @patch("time.sleep")
    def test_repeated_response_body_timeouts_propagate(self, sleep):
        timeout = requests.ConnectionError(ReadTimeoutError(None, "/", "Read timed out"))
        session = MagicMock()
        session.get.side_effect = timeout

        with self.assertRaises(requests.ConnectionError):
            list(fetch_pages(session))
        self.assertEqual(session.get.call_count, 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4])

    @patch("time.sleep")
    def test_unrelated_connection_error_is_not_retried(self, sleep):
        session = MagicMock()
        session.get.side_effect = requests.ConnectionError("unrelated connection error")
        with self.assertRaises(requests.ConnectionError):
            list(fetch_pages(session))
        session.get.assert_called_once()
        sleep.assert_not_called()


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.snowpark = MagicMock()

    def published(self):
        return any(
            f"CREATE OR REPLACE TABLE {TARGET}" in call.args[0]
            for call in self.snowpark.sql.call_args_list
        )

    def test_publishes_only_after_all_rows_and_count_check(self):
        self.snowpark.table.return_value.count.return_value = 2
        with patch(
            "data.load_cms_data.fetch_pages",
            return_value=iter(
                [
                    [{**IDENTITY_ROW, "flag": ""}],
                    [{"flag": None, **IDENTITY_ROW, "Prscrbr_NPI": "002"}],
                ]
            ),
        ):
            self.assertEqual(load_data(self.snowpark, MagicMock()), 2)
        self.assertTrue(self.published())
        self.assertEqual(
            [call.args[0] for call in self.snowpark.create_dataframe.call_args_list],
            [[("001", "Example", "Person", "")], [("002", "Example", "Person", None)]],
        )
        calls = self.snowpark.create_dataframe.call_args_list
        self.assertEqual(
            calls[0].kwargs["schema"].names,
            ["PRSCRBR_NPI", "PRSCRBR_LAST_ORG_NAME", "PRSCRBR_FIRST_NAME", "FLAG"],
        )
        writes = (
            self.snowpark.create_dataframe.return_value.write.save_as_table.call_args_list
        )
        self.assertEqual(
            [call.kwargs["mode"] for call in writes], ["errorifexists", "append"]
        )
        self.assertTrue(all(call.kwargs["table_type"] == "temporary" for call in writes))
        sql = self.snowpark.sql.call_args.args[0]
        self.assertIn("COPY GRANTS", sql)
        for column in ("PRSCRBR_NPI", "PRSCRBR_LAST_ORG_NAME", "PRSCRBR_FIRST_NAME"):
            self.assertIn(
                f'"{column}" VARCHAR WITH MASKING POLICY {MASKING_POLICY} '
                f"WITH TAG ({SENSITIVITY_TAG} = 'SENSITIVE')",
                sql,
            )
        self.assertEqual(sql.count("WITH MASKING POLICY"), 3)
        self.assertEqual(sql.count("WITH TAG"), 3)
        self.snowpark.sql.return_value.collect.assert_called_once()

    def test_no_publication_on_empty_data_drift_or_count_mismatch(self):
        for pages, count in (
            ([], 0),
            ([[IDENTITY_ROW], [{"changed": "2"}]], 2),
            ([[IDENTITY_ROW]], 0),
        ):
            with self.subTest(pages=pages):
                self.snowpark.reset_mock()
                self.snowpark.table.return_value.count.return_value = count
                with patch("data.load_cms_data.fetch_pages", return_value=iter(pages)):
                    with self.assertRaises((ValueError, RuntimeError)):
                        load_data(self.snowpark, MagicMock())
                self.assertFalse(self.published())

    def test_no_publication_on_insert_failure(self):
        self.snowpark.create_dataframe.return_value.write.save_as_table.side_effect = (
            RuntimeError("insert failed")
        )
        with patch(
            "data.load_cms_data.fetch_pages", return_value=iter([[IDENTITY_ROW]])
        ):
            with self.assertRaisesRegex(RuntimeError, "insert failed"):
                load_data(self.snowpark, MagicMock())
        self.assertFalse(self.published())

    def test_no_publication_if_later_page_is_not_wyoming(self):
        session = mock_session(
            [{**IDENTITY_ROW, "Prscrbr_State_Abrvtn": "WY"}],
            [{"Prscrbr_State_Abrvtn": "NY"}],
        )
        with self.assertRaisesRegex(ValueError, "non-Wyoming"):
            load_data(self.snowpark, session)
        self.assertFalse(self.published())

    def test_missing_identity_column_prevents_publication(self):
        incomplete = dict(IDENTITY_ROW)
        del incomplete["Prscrbr_NPI"]
        with patch("data.load_cms_data.fetch_pages", return_value=iter([[incomplete]])):
            with self.assertRaisesRegex(ValueError, "identity columns missing"):
                load_data(self.snowpark, MagicMock())
        self.snowpark.create_dataframe.assert_not_called()
        self.assertFalse(self.published())


if __name__ == "__main__":
    unittest.main()
