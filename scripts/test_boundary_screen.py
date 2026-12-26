"""Checks for scientific classification errors in the boundary data screen."""
from datetime import date
import unittest

from boundary_screen import classify_history, describe_dates, response_semantics


class BoundaryScreenChecks(unittest.TestCase):
    def test_zero_and_missing_day_are_distinct(self):
        result, values = describe_dates([
            {"timestamp":"2015070100","views":0},
            {"timestamp":"2015070300","views":4},
        ],date(2015,7,1),date(2015,7,3))
        self.assertEqual(result["zero_observations_returned"],1)
        self.assertEqual(result["missing_days"],1)
        self.assertNotIn("2015-07-02",values)
        self.assertFalse(result["complete_observed_api_series"])

    def test_duplicate_dates_do_not_establish_complete_coverage(self):
        result,_=describe_dates([
            {"timestamp":"2015070100","views":3},
            {"timestamp":"2015070100","views":3},
        ],date(2015,7,1),date(2015,7,1))
        self.assertEqual(result["duplicate_dates"],1)
        self.assertFalse(result["complete_observed_api_series"])

    def test_start_date_midnight_and_identity_changes(self):
        row={"current_title_confirmed":True,"current_redirect":False,"current_missing":False,
             "earliest_visible_revision_timestamp":"2015-07-01T12:00:00Z"}
        config={"historical_start":"2015-07-01"}
        self.assertEqual(classify_history(row,config),"later_visible_history")
        row["earliest_visible_revision_timestamp"]="2015-07-01T00:00:00Z"
        self.assertEqual(classify_history(row,config),"supported_before_start")
        row["current_title_confirmed"]=False
        self.assertEqual(classify_history(row,config),"identity_unresolved")

    def test_wrong_agent_and_article_are_not_silently_compared(self):
        row={"exact_api_title_key":"Example"}
        item={"project":"en.wikipedia","access":"all-access","agent":"all-agents",
              "article":"Different","granularity":"daily","timestamp":"2015070100","views":1}
        self.assertEqual(response_semantics({"items":[item]},row),["unexpected_agent","unexpected_article"])
        self.assertEqual(response_semantics({},row),["missing_or_empty_items_in_http_200"])


if __name__ == "__main__":
    unittest.main()
