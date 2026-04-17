from io import StringIO, BytesIO
import json

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.models.analyze_review import analyze_review


app = FastAPI(title="Reviews AI API")


REVIEW_COLUMN_CANDIDATES = [
    "review_text",
    "review",
    "text",
    "comment",
    "feedback",
]

REASON_LABELS = {
    "quality": "качество",
    "broken": "поломка",
    "not_as_described": "не соответствует описанию",
    "price": "цена",
    "delivery": "доставка",
    "packaging": "упаковка",
    "dirty": "грязный товар",
    "usability": "удобство",
}


class ReviewRequest(BaseModel):
    text: str


class ReviewResponse(BaseModel):
    text: str
    sentiment: str
    raw_sentiment: str
    reasons: list[str]


class BatchReviewRequest(BaseModel):
    reviews: list[str]


class BatchReviewResponse(BaseModel):
    results: list[ReviewResponse]


@app.get("/")
def root():
    return {"message": "Reviews AI API is running"}


@app.post("/analyze", response_model=ReviewResponse)
def analyze(request: ReviewRequest):
    try:
        return analyze_review(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-batch", response_model=BatchReviewResponse)
def analyze_batch(request: BatchReviewRequest):
    try:
        results = [analyze_review(text) for text in request.reviews]
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def detect_review_column(df: pd.DataFrame) -> str:
    columns_lower = {col.lower(): col for col in df.columns}

    for candidate in REVIEW_COLUMN_CANDIDATES:
        if candidate.lower() in columns_lower:
            return columns_lower[candidate.lower()]

    raise HTTPException(
        status_code=400,
        detail=(
            "Не найдена колонка с отзывами. "
            f"Ожидалась одна из: {REVIEW_COLUMN_CANDIDATES}"
        ),
    )


def build_summary(results: list[dict]) -> dict:
    total_reviews = len(results)

    sentiment_counts = {
        "positive": 0,
        "neutral": 0,
        "negative": 0,
    }

    reason_counts: dict[str, int] = {}

    for item in results:
        sentiment = item["sentiment"]
        if sentiment in sentiment_counts:
            sentiment_counts[sentiment] += 1

        if sentiment == "negative":
            for reason in item["reasons"]:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

    def make_percent(count: int, total: int) -> float:
        if total == 0:
            return 0.0
        return round((count / total) * 100, 2)

    sentiment_summary = {
        key: {
            "count": value,
            "percent": make_percent(value, total_reviews),
        }
        for key, value in sentiment_counts.items()
    }

    negative_count = sentiment_counts["negative"]

    negative_reasons_summary = {
        key: {
            "count": value,
            "percent_of_negative": make_percent(value, negative_count),
        }
        for key, value in sorted(
            reason_counts.items(),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    positive_percent = sentiment_summary["positive"]["percent"]
    negative_percent = sentiment_summary["negative"]["percent"]
    neutral_percent = sentiment_summary["neutral"]["percent"]

    # Общая оценка товара
    if negative_percent >= 50:
        overall_label = "negative"
    elif positive_percent >= 50:
        overall_label = "positive"
    else:
        overall_label = "mixed"

    # Главная проблема
    main_problem = None
    if negative_reasons_summary:
        raw_problem = next(iter(negative_reasons_summary.keys()))
        main_problem = REASON_LABELS.get(raw_problem, raw_problem)

    # Короткий вывод
    if total_reviews == 0:
        short_conclusion = "Отзывы отсутствуют."
    elif overall_label == "positive":
        if main_problem:
            short_conclusion = (
                f"Товар в целом оценивается положительно, "
                f"но часть пользователей жалуется на: {main_problem}."
            )
        else:
            short_conclusion = "Товар в целом оценивается положительно."
    elif overall_label == "negative":
        if main_problem:
            short_conclusion = (
                f"У товара высокий процент негативных отзывов. "
                f"Чаще всего жалуются на: {main_problem}."
            )
        else:
            short_conclusion = "У товара высокий процент негативных отзывов."
    else:
        if main_problem:
            short_conclusion = (
                f"Отзывы о товаре смешанные. "
                f"Самая частая проблема: {main_problem}."
            )
        else:
            short_conclusion = "Отзывы о товаре смешанные."

    insights = {
        "overall_label": overall_label,
        "main_problem": main_problem,
        "short_conclusion": short_conclusion,
    }

    return {
        "total_reviews": total_reviews,
        "sentiment_summary": sentiment_summary,
        "negative_reasons_summary": negative_reasons_summary,
        "insights": insights,
    }


async def read_uploaded_csv(file: UploadFile) -> tuple[pd.DataFrame, str]:
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Нужен CSV-файл.")

    content = await file.read()

    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError:
        decoded = content.decode("utf-8-sig", errors="ignore")

    try:
        df = pd.read_csv(StringIO(decoded))
    except Exception:
        df = pd.read_csv(StringIO(decoded), sep=";")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV пустой.")

    review_column = detect_review_column(df)

    df = df.copy()
    df[review_column] = df[review_column].fillna("").astype(str).str.strip()
    df = df[df[review_column] != ""].copy()

    if df.empty:
        raise HTTPException(status_code=400, detail="В CSV нет непустых отзывов.")

    return df, review_column


@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)):
    try:
        df, review_column = await read_uploaded_csv(file)

        results = []
        for text in df[review_column]:
            results.append(analyze_review(text))

        summary = build_summary(results)

        return {
            "file_name": file.filename,
            "detected_review_column": review_column,
            "summary": summary,
            "results": results,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze-csv-download")
async def analyze_csv_download(file: UploadFile = File(...)):
    try:
        df, review_column = await read_uploaded_csv(file)

        results = []
        for text in df[review_column]:
            results.append(analyze_review(text))

        results_df = pd.DataFrame(results)

        output_df = df.copy().reset_index(drop=True)
        output_df["sentiment"] = results_df["sentiment"]
        output_df["raw_sentiment"] = results_df["raw_sentiment"]
        output_df["reasons"] = results_df["reasons"].apply(
            lambda x: ", ".join(x) if isinstance(x, list) else ""
        )

        csv_buffer = StringIO()
        output_df.to_csv(csv_buffer, index=False)
        csv_bytes = BytesIO(csv_buffer.getvalue().encode("utf-8-sig"))

        original_name = file.filename.rsplit(".", 1)[0]
        output_filename = f"{original_name}_analyzed.csv"

        return StreamingResponse(
            csv_bytes,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{output_filename}"'
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))