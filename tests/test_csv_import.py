import unittest

import pandas as pd

from csv_import import (
    prepare_comments_dataframe,
    resolve_text_column,
    summarize_sentiments,
)


class CsvImportTests(unittest.TestCase):
    def test_accepts_xquik_text_column_and_adds_defaults(self):
        dataframe = pd.DataFrame({"text": [" Great launch ", "  "]})

        result = prepare_comments_dataframe(dataframe, source="Xquik")

        self.assertEqual(result["Comment"].tolist(), ["Great launch"])
        self.assertEqual(result["Author"].tolist(), ["Xquik"])
        self.assertEqual(result["Likes"].tolist(), [0])
        self.assertIn("TimeStamp", result.columns)

    def test_resolves_comment_column_case_insensitively(self):
        dataframe = pd.DataFrame({"COMMENTS": ["Useful video"]})

        self.assertEqual(resolve_text_column(dataframe), "COMMENTS")

    def test_rejects_csv_without_text_column(self):
        dataframe = pd.DataFrame({"rating": [5]})

        with self.assertRaisesRegex(ValueError, "CSV must include one text column"):
            prepare_comments_dataframe(dataframe)

    def test_summarizes_sentiment_percentages(self):
        dataframe = pd.DataFrame(
            {
                "Sentiment": ["Positive", "Neutral", "Negative", "Positive"],
                "Confidence": [0.9, 0.6, 0.8, 0.7],
            }
        )

        summary = summarize_sentiments(dataframe)

        self.assertEqual(summary["total_comments"], 4)
        self.assertEqual(summary["positive"], 2)
        self.assertEqual(summary["neutral"], 1)
        self.assertEqual(summary["negative"], 1)
        self.assertEqual(summary["positive_pct"], 50.0)
        self.assertEqual(summary["neutral_pct"], 25.0)
        self.assertEqual(summary["negative_pct"], 25.0)


if __name__ == "__main__":
    unittest.main()
