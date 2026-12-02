import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from docx import Document

from assistant import handle, write_docx

ROOT = Path(__file__).resolve().parent


def example(name):
    return json.loads((ROOT / "examples" / f"{name}.json").read_text())


class EmployeeAssistantTests(TestCase):
    def test_vacation_excludes_holiday_but_keeps_weekend_and_prepares_draft(self):
        result = handle(example("vacation"))
        self.assertEqual(result["vacation_days"], 6)
        self.assertEqual(result["excluded_holidays"], ["2026-06-12"])
        self.assertEqual(result["remaining_from_hr_balance"], 14)
        self.assertEqual(result["draft"]["title"], "Заявление на отпуск")

    def test_vacation_does_not_invent_balance_or_prepare_draft_if_insufficient(self):
        request = example("vacation")
        for balance in (None, 2):
            result = handle({**request, "hr_balance_days": balance})
            self.assertIsNone(result["remaining_from_hr_balance"])
            self.assertNotIn("draft", result)

    def test_trip_uses_policy_tracks_tax_threshold_and_handles_daily_return(self):
        request = example("trip")
        result = handle(request)
        self.assertEqual(result["per_diem_rub"], "3300.00")
        self.assertEqual(result["per_diem_above_ndfl_exemption_rub"], "1200.00")
        self.assertEqual(handle({**request, "daily_return": True})["per_diem_rub"], "0.00")
        self.assertEqual(handle({**request, "daily_return": None})["status"], "needs_review")
        self.assertEqual(handle({**request, "domestic": False})["status"], "needs_review")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trip.docx"
            write_docx(result["draft"], path)
            text = " ".join(paragraph.text for paragraph in Document(path).paragraphs)
            self.assertIn("Москва / Казань / Москва", text)

    def test_sick_splits_payers(self):
        result = handle(example("sick"))
        self.assertEqual(result["insurance_tenure_percent"], 80)
        self.assertEqual(result["employer_gross_rub"], "8876.71")
        self.assertEqual(result["sfr_gross_rub"], "11835.62")
        self.assertEqual(result["gross_total_rub"], "20712.33")

    def test_sick_month_lengths_and_under_six_months(self):
        request = example("sick")
        result = handle({
            **request, "start": "2026-01-31", "end": "2026-02-02", "tenure_months": 5,
        })
        self.assertEqual(result["monthly_floor_daily_rub"], {"2026-01": "873.97", "2026-02": "967.61"})
        self.assertEqual(result["employer_gross_rub"], "2809.18")
        self.assertEqual(result["sfr_gross_rub"], "0.00")

    def test_sick_annual_caps_and_nonstandard_request(self):
        request = example("sick")
        result = handle({
            **request, "tenure_months": 96,
            "earnings_by_year": {"2024": "10000000", "2025": "4000000"},
        })
        self.assertEqual(result["average_daily_earnings_rub"], "6827.40")
        self.assertEqual(handle({**request, "standard_case": False})["status"], "needs_review")

    def test_consultation_cites_tax_and_internal_policy(self):
        result = handle(example("consult"))
        self.assertEqual([item["id"] for item in result["sources"]], ["T217", "H2"])

    def test_unknown_question_and_unsupported_year(self):
        self.assertEqual(handle({"topic": "vacation", "question": "Как купить велосипед?"})["status"], "needs_review")
        result = handle({**example("vacation"), "start": "2027-05-01", "end": "2027-05-10"})
        self.assertEqual(result["status"], "needs_review")
