"""Core data profiling, cleaning, and Gemini-powered analysis engine."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-helium"
AVAILABLE_MODELS = [
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-4-carbon",
    "gemini-4-neon",
]


def get_client(api_key: str) -> genai.Client:
    """Create a Gemini Developer API client."""
    if not api_key or not api_key.strip():
        raise ValueError("Please provide a valid Gemini API key.")
    return genai.Client(api_key=api_key.strip())


def load_dataset(uploaded_file: Any) -> pd.DataFrame:
    """Load CSV, Excel (.xlsx/.xls), or JSON file into a DataFrame."""
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".json"):
        return pd.read_json(uploaded_file)
    raise ValueError(f"Unsupported file format: {uploaded_file.name}. Use CSV, Excel, or JSON.")


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a comprehensive data quality and statistical profile."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns.tolist()

    missing_series = df.isna().sum()
    missing_pct = (missing_series / max(len(df), 1) * 100).round(2)

    column_summary = []
    for col in df.columns:
        non_null = int(df[col].notna().sum())
        miss = int(missing_series[col])
        unique_cnt = int(df[col].nunique(dropna=True))
        entry = {
            "column": col,
            "dtype": str(df[col].dtype),
            "non_null": non_null,
            "missing": miss,
            "missing_pct": float(missing_pct[col]),
            "unique": unique_cnt,
        }
        column_summary.append(entry)

    # Detect numeric outliers using IQR rule
    outlier_summary = {}
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 4:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        if count > 0:
            outlier_summary[col] = {
                "outlier_count": count,
                "lower_bound": round(float(lower), 2),
                "upper_bound": round(float(upper), 2),
            }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(missing_series.sum()),
        "missing_pct_overall": round(
            float(missing_series.sum() / max(df.size, 1) * 100), 2
        ),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "column_summary": pd.DataFrame(column_summary),
        "outliers": outlier_summary,
    }


def clean_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    trim_whitespace: bool = True,
    parse_dates: bool = True,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
) -> tuple[pd.DataFrame, list[str]]:
    """Apply user-selected cleaning steps and return (cleaned_df, log)."""
    cleaned = df.copy()
    actions: list[str] = []

    if trim_whitespace:
        obj_cols = cleaned.select_dtypes(include=["object"]).columns
        trimmed_cols = 0
        for col in obj_cols:
            before = cleaned[col].copy()
            cleaned[col] = cleaned[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
            if not before.equals(cleaned[col]):
                trimmed_cols += 1
        if trimmed_cols:
            actions.append(f"Trimmed whitespace in {trimmed_cols} text column(s).")

    if parse_dates:
        date_parsed = []
        for col in cleaned.select_dtypes(include=["object"]).columns:
            if any(k in col.lower() for k in ("date", "time", "created", "updated", "timestamp")):
                converted = pd.to_datetime(cleaned[col], errors="coerce")
                valid_ratio = converted.notna().sum() / max(cleaned[col].notna().sum(), 1)
                if valid_ratio >= 0.8:
                    cleaned[col] = converted
                    date_parsed.append(col)
        if date_parsed:
            actions.append(f"Parsed datetime column(s): {', '.join(date_parsed)}.")

    if drop_duplicates:
        dup_count = int(cleaned.duplicated().sum())
        if dup_count > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            actions.append(f"Removed {dup_count} duplicate row(s).")

    if numeric_strategy != "none":
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        filled_num = []
        for col in num_cols:
            miss = int(cleaned[col].isna().sum())
            if miss == 0:
                continue
            if numeric_strategy == "median":
                fill_val = cleaned[col].median()
            elif numeric_strategy == "mean":
                fill_val = cleaned[col].mean()
            elif numeric_strategy == "zero":
                fill_val = 0
            else:
                continue
            if pd.notna(fill_val):
                cleaned[col] = cleaned[col].fillna(fill_val)
                filled_num.append(f"{col} ({miss})")
        if filled_num:
            actions.append(
                f"Imputed numeric missing values ({numeric_strategy}): {', '.join(filled_num)}."
            )

    if categorical_strategy == "mode":
        cat_cols = cleaned.select_dtypes(include=["object", "category"]).columns
        filled_cat = []
        for col in cat_cols:
            miss = int(cleaned[col].isna().sum())
            if miss == 0:
                continue
            modes = cleaned[col].mode(dropna=True)
            if not modes.empty:
                cleaned[col] = cleaned[col].fillna(modes.iloc[0])
                filled_cat.append(f"{col} ({miss})")
        if filled_cat:
            actions.append(
                f"Imputed categorical missing values (mode): {', '.join(filled_cat)}."
            )
    elif categorical_strategy == "unknown":
        cat_cols = cleaned.select_dtypes(include=["object", "category"]).columns
        filled_cat = []
        for col in cat_cols:
            miss = int(cleaned[col].isna().sum())
            if miss == 0:
                continue
            cleaned[col] = cleaned[col].fillna("Unknown")
            filled_cat.append(f"{col} ({miss})")
        if filled_cat:
            actions.append(
                f"Filled categorical missing values with 'Unknown': {', '.join(filled_cat)}."
            )

    if not actions:
        actions.append("No changes were needed; dataset is already clean.")

    return cleaned, actions


def build_dataset_context(df: pd.DataFrame, max_sample_rows: int = 8) -> str:
    """Create a concise, high-signal schema and statistical context for Gemini."""
    profile = profile_dataframe(df)
    schema_lines = [
        f"- {row['column']} ({row['dtype']}): {row['unique']} unique, {row['missing']} missing ({row['missing_pct']}%)"
        for _, row in profile["column_summary"].iterrows()
    ]

    numeric_stats = ""
    if profile["numeric_cols"]:
        numeric_stats = df[profile["numeric_cols"]].describe().round(2).to_string()

    top_values_lines = []
    for col in profile["categorical_cols"][:8]:
        vc = df[col].value_counts(dropna=True).head(5).to_dict()
        top_values_lines.append(f"- {col}: {vc}")

    sample_csv = df.head(max_sample_rows).to_csv(index=False)

    parts = [
        f"Dataset shape: {profile['rows']} rows x {profile['columns']} columns",
        f"Duplicate rows: {profile['duplicate_rows']}",
        f"Total missing cells: {profile['total_missing_cells']} ({profile['missing_pct_overall']}%)",
        "Schema:\n" + "\n".join(schema_lines),
    ]
    if numeric_stats:
        parts.append("Numeric summary statistics:\n" + numeric_stats)
    if top_values_lines:
        parts.append("Top categorical values:\n" + "\n".join(top_values_lines))
    if profile["outliers"]:
        parts.append("IQR outlier summary:\n" + json.dumps(profile["outliers"], indent=2))
    parts.append(f"Sample rows (first {min(max_sample_rows, len(df))}):\n{sample_csv}")
    return "\n\n".join(parts)


def strip_code_fences(text: str) -> str:
    """Remove ```lang ... ``` wrappers from model responses."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n", "", cleaned)
    cleaned = re.sub(r"\n```\s*$", "", cleaned)
    return cleaned.strip()


def generate_executive_report(
    api_key: str,
    df: pd.DataFrame,
    model: str = DEFAULT_MODEL,
    business_context: str = "",
) -> str:
    """Ask Gemini to produce an executive-ready analytical report from the dataset profile."""
    client = get_client(api_key)
    context = build_dataset_context(df)
    ctx_note = f"\nBusiness goal / context from user:\n{business_context}\n" if business_context.strip() else ""

    prompt = f"""You are a senior data analyst. Analyze the dataset summary below and write a crisp, practical executive insights report in Markdown.
{ctx_note}
Dataset summary:
{context}

Structure your report with these exact sections:
1. **Executive Summary** — 2 to 3 crisp sentences summarizing what the dataset shows.
2. **Key Findings & Trends** — 4 to 6 bullet points grounded ONLY in the exact numbers from the summary.
3. **Data Quality & Risk Flags** — Missing values, duplicates, skewness, outliers, or caveats to watch before acting.
4. **Recommended Actions** — 3 to 5 concrete, prioritized next steps for a decision-maker.
5. **High-Value Follow-Up Questions** — 3 specific questions worth investigating further on this dataset.

Do not invent numbers that do not appear in the dataset summary."""

    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or "No report generated."


def suggest_charts(
    api_key: str,
    df: pd.DataFrame,
    model: str = DEFAULT_MODEL,
    max_charts: int = 4,
) -> list[dict[str, Any]]:
    """Ask Gemini to suggest structured Plotly chart specifications as JSON."""
    client = get_client(api_key)
    context = build_dataset_context(df, max_sample_rows=5)
    valid_cols = list(df.columns)

    prompt = f"""You are a data visualization expert. Given this dataset summary, recommend up to {max_charts} insightful charts using ONLY exact column names from this list:
{valid_cols}

Dataset summary:
{context}

Return ONLY a valid JSON array (no markdown fences, no extra prose). Each object must have:
- "title": short descriptive chart title
- "chart_type": one of "bar", "line", "scatter", "histogram", "box", "pie"
- "x": exact column name for x-axis (or names for pie)
- "y": exact column name for y-axis (or null for histogram)
- "color": exact categorical column name or null
- "agg": one of "sum", "mean", "count", "none"
- "reason": one concise sentence explaining why this chart is useful"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw = strip_code_fences(response.text or "[]")
    specs = json.loads(raw)
    if not isinstance(specs, list):
        return []
    return specs[:max_charts]


def render_chart_from_spec(df: pd.DataFrame, spec: dict[str, Any]):
    """Render a Plotly Express figure from a Gemini-suggested chart spec."""
    chart_type = str(spec.get("chart_type", "bar")).lower()
    x = spec.get("x")
    y = spec.get("y")
    color = spec.get("color")
    agg = str(spec.get("agg", "none")).lower()
    title = spec.get("title", "Chart")

    if x not in df.columns:
        return None
    if y is not None and y not in df.columns:
        y = None
    if color is not None and color not in df.columns:
        color = None

    plot_df = df.copy()

    if chart_type == "histogram":
        return px.histogram(plot_df, x=x, color=color, title=title, template="plotly_white")

    if chart_type == "box":
        return px.box(plot_df, x=x, y=y, color=color, title=title, template="plotly_white")

    if chart_type == "scatter" and y is not None:
        return px.scatter(plot_df, x=x, y=y, color=color, title=title, template="plotly_white")

    if chart_type == "pie":
        if y is not None and pd.api.types.is_numeric_dtype(plot_df[y]):
            grouped = plot_df.groupby(x, as_index=False)[y].sum()
            return px.pie(grouped, names=x, values=y, title=title, hole=0.35, template="plotly_white")
        counts = plot_df[x].value_counts().reset_index()
        counts.columns = [x, "count"]
        return px.pie(counts, names=x, values="count", title=title, hole=0.35, template="plotly_white")

    if chart_type in ("bar", "line"):
        if y is not None and pd.api.types.is_numeric_dtype(plot_df[y]) and agg in ("sum", "mean", "count"):
            group_cols = [x] + ([color] if color and color != x else [])
            if agg == "sum":
                grouped = plot_df.groupby(group_cols, as_index=False)[y].sum()
            elif agg == "mean":
                grouped = plot_df.groupby(group_cols, as_index=False)[y].mean()
            else:
                grouped = plot_df.groupby(group_cols, as_index=False)[y].count()
            grouped = grouped.sort_values(by=x)
            fn = px.bar if chart_type == "bar" else px.line
            return fn(grouped, x=x, y=y, color=color, title=title, template="plotly_white")
        fn = px.bar if chart_type == "bar" else px.line
        return fn(plot_df, x=x, y=y, color=color, title=title, template="plotly_white")

    return None


def answer_question(
    api_key: str,
    df: pd.DataFrame,
    question: str,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Generate and run safe Pandas/Plotly code for a user question, then explain the answer."""
    client = get_client(api_key)
    context = build_dataset_context(df, max_sample_rows=5)

    code_prompt = f"""You are a Python data analyst. Write clean Python code to answer the user's question using the already-loaded pandas DataFrame named `df`.

Available variables: `df` (pandas DataFrame), `pd`, `np`, `px` (plotly.express).
Rules:
- Do NOT import anything, do NOT read/write files, do NOT call network or OS functions.
- Store the primary computed answer in a variable named `result` (DataFrame, Series, scalar, dict, or string).
- If a chart helps answer the question, optionally create a Plotly Express figure named `fig` (otherwise leave `fig = None`).
- Handle missing values safely.
- Return ONLY Python code (no markdown fences, no explanation).

Dataset summary:
{context}

User question: {question}"""

    code_resp = client.models.generate_content(model=model, contents=code_prompt)
    code = strip_code_fences(code_resp.text or "")

    # Basic safety guard against imports, file/OS access, or dangerous builtins
    forbidden_patterns = [
        r"\bimport\b",
        r"\b__import__\b",
        r"\bopen\s*\(",
        r"\beval\s*\(",
        r"\bexec\s*\(",
        r"\bos\.",
        r"\bsys\.",
        r"\bsubprocess\.",
        r"\bshutil\.",
        r"\bpathlib\.",
    ]
    for pat in forbidden_patterns:
        if re.search(pat, code):
            return {
                "code": code,
                "result": None,
                "fig": None,
                "answer": "Blocked potentially unsafe code generated for this query. Please rephrase your question.",
                "error": "Safety guard triggered.",
            }

    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    local_env: dict[str, Any] = {
        "df": df.copy(),
        "pd": pd,
        "np": np,
        "px": px,
        "result": None,
        "fig": None,
    }

    try:
        exec(code, {"__builtins__": safe_builtins}, local_env)
    except Exception as exc:
        return {
            "code": code,
            "result": None,
            "fig": None,
            "answer": f"Could not execute the generated analysis code: {exc}",
            "error": str(exc),
        }

    result_obj = local_env.get("result")
    fig_obj = local_env.get("fig")

    if isinstance(result_obj, pd.DataFrame):
        result_text = result_obj.head(25).to_string(index=False)
    elif isinstance(result_obj, pd.Series):
        result_text = result_obj.head(25).to_string()
    else:
        result_text = str(result_obj)

    explain_prompt = f"""You are a concise, clear data analyst. Answer the user's question based strictly on the computed result below.

User question: {question}
Computed result:
{result_text}

Write a direct, insightful 2 to 4 sentence explanation mentioning the exact numbers."""

    explain_resp = client.models.generate_content(model=model, contents=explain_prompt)
    return {
        "code": code,
        "result": result_obj,
        "fig": fig_obj,
        "answer": explain_resp.text or result_text,
        "error": None,
    }
