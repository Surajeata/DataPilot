# AI Data Analyst (Streamlit + Gemini API)

An end-to-end automated data analyst app built with **Streamlit** and the official **Google GenAI Python SDK (`google-genai`)**. Upload any CSV, Excel, or JSON dataset to get instant profiling, one-click cleaning, AI-recommended Plotly charts, an executive insights report, and natural-language Q&A backed by live Python/Pandas execution.

## Features

- **Data Profiling:** Row/column counts, missing-value breakdown, duplicate detection, summary statistics, and IQR outlier detection.
- **Automated Cleaning:** Trim whitespace, parse date/time columns, drop duplicates, impute missing numeric (median/mean/zero) and categorical (mode/Unknown) values, and download the cleaned CSV.
- **Auto Visuals:** Gemini recommends the best chart specs as structured JSON and renders interactive Plotly charts.
- **Executive Insights Report:** One-click Markdown report with Executive Summary, Key Findings, Data Quality Flags, Recommended Actions, and Follow-Up Questions (downloadable as `.md`).
- **Ask Your Data (Q&A):** Natural-language questions converted to Python/Pandas/Plotly code, executed safely with a restricted namespace and import guard, and explained in plain language.
- **Built-in Sample Data:** Includes `sample_data.csv` (with a deliberate missing value in `ORD-1035`) so you can test immediately.

## Important Note About Gemini API Keys & Google AI Plus

Your **Google AI Plus** subscription is for the consumer Gemini app and does **not** include monthly Gemini API credits (monthly API credits are included only with Google AI Pro and Ultra plans).

To run this app:
1. Go to [Google AI Studio API Keys](https://aistudio.google.com/api-keys) and create a Gemini API key.
2. You can use Google AI Studio's free tier where available, or link pay-as-you-go Prepay Cloud Billing (usually a $5 minimum deposit) with monthly spend caps.

## Local Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key (optional — you can also paste it in the sidebar)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_actual_key

# 4. Run the Streamlit app
streamlit run app.py
```

## Project Structure

```text
ai_data_analyst/
├── app.py               # Streamlit multi-tab frontend
├── analyst_engine.py    # Profiling, cleaning, safe Q&A runner, Gemini API integration
├── sample_data.csv      # Sample sales dataset for instant testing
├── requirements.txt     # Python dependencies
├── .env.example         # API key template
├── .gitignore
└── README.md
```

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repository (make sure `.env` is ignored).
2. On [share.streamlit.io](https://share.streamlit.io), select the repo and `app.py`.
3. Add `GEMINI_API_KEY = "your_key"` under **App Settings → Secrets** (or let users enter their own key in the sidebar).
