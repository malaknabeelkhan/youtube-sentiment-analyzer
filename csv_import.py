import pandas as pd


TEXT_COLUMN_ALIASES = (
    "comment",
    "comments",
    "text",
    "tweet",
    "tweets",
    "body",
    "message",
    "content",
)


def _normalize_column_name(column_name):
    return "".join(character for character in column_name.lower() if character.isalnum())


def resolve_text_column(dataframe):
    normalized_columns = {
        _normalize_column_name(str(column)): column for column in dataframe.columns
    }

    for alias in TEXT_COLUMN_ALIASES:
        column = normalized_columns.get(_normalize_column_name(alias))
        if column is not None:
            return column

    allowed_columns = ", ".join(TEXT_COLUMN_ALIASES)
    raise ValueError(f"CSV must include one text column: {allowed_columns}.")


def prepare_comments_dataframe(dataframe, source="CSV import"):
    text_column = resolve_text_column(dataframe)
    prepared = dataframe.copy()
    prepared["Comment"] = prepared[text_column].fillna("").astype(str).str.strip()
    prepared = prepared[prepared["Comment"] != ""].copy()

    if prepared.empty:
        raise ValueError("CSV must include at least one non-empty comment.")

    if "Author" not in prepared.columns:
        prepared["Author"] = source
    if "Likes" not in prepared.columns:
        prepared["Likes"] = 0
    if "TimeStamp" not in prepared.columns:
        prepared["TimeStamp"] = pd.Timestamp.utcnow().isoformat()

    return prepared


def summarize_sentiments(dataframe):
    total_comments = len(dataframe)
    if total_comments == 0:
        raise ValueError("No analyzed comments available.")

    positive = int((dataframe["Sentiment"] == "Positive").sum())
    neutral = int((dataframe["Sentiment"] == "Neutral").sum())
    negative = int((dataframe["Sentiment"] == "Negative").sum())

    return {
        "total_comments": total_comments,
        "positive": positive,
        "neutral": neutral,
        "negative": negative,
        "avg_confidence": dataframe["Confidence"].mean(),
        "positive_pct": positive / total_comments * 100,
        "neutral_pct": neutral / total_comments * 100,
        "negative_pct": negative / total_comments * 100,
    }
