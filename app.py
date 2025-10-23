# app.py
import streamlit as st
import pdfplumber
import re
import pandas as pd
import os
from typing import List, Dict
import openai
from datetime import datetime

# ---------- Config ----------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")  # set on Streamlit Cloud secrets
openai.api_key = OPENAI_API_KEY

st.set_page_config(page_title="AI Bank Statement Analyzer", layout="wide")

# ---------- Helpers ----------
def extract_lines_from_pdf(file_bytes) -> List[str]:
    """Extract raw lines of text from a PDF (pdfplumber)."""
    lines = []
    with pdfplumber.open(file_bytes) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            for ln in text.splitlines():
                cleaned = ln.strip()
                if cleaned:
                    lines.append(cleaned)
    return lines

amount_rx = re.compile(r"(\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?)")

def parse_transactions(lines: List[str]) -> pd.DataFrame:
    """
    Heuristic parser:
    - Tries to detect deposits & withdrawals from lines.
    - If a line contains common deposit keywords, treat it as deposit candidate.
    - Otherwise, find numbers in line and heuristically decide.
    """
    rows = []
    for ln in lines:
        # skip heading lines that are obviously not transactions
        if re.search(r"(Date\s+Particulars|Statement for A/c|Customer Id|Opening Balance|Branch Name|IFSC)", ln, re.I):
            continue

        # find all numeric tokens
        nums = amount_rx.findall(ln)
        nums_clean = [n.replace(",", "") for n in nums]
        nums_float = []
        for n in nums_clean:
            try:
                nums_float.append(float(n))
            except:
                pass

        # Heuristics - deposit keywords
        deposit_keywords = ["CASH DEPOSIT", "CASH DEPOSIT SELF", "CASH DEPOSIT REASI", "UPI/CR", "MOB-IMPS-CR", "CR/", "BY CLG:DEL ACCTS"] 
        withdrawal_keywords = ["NEFT DR", "RTGS DR", "FUND TRANSFER DEBIT", "NEFT DR-", "WITHDRAWAL", "DR-"]

        is_deposit = any(k in ln.upper() for k in deposit_keywords)
        is_withdrawal = any(k in ln.upper() for k in withdrawal_keywords)

        # choose candidate amount: last number in line (common for statements)
        amt = nums_float[-1] if nums_float else None

        # if a deposit keyword and amt present => deposit
        if amt is not None:
            kind = "Deposit" if is_deposit and not is_withdrawal else ("Withdrawal" if is_withdrawal and not is_deposit else "Unknown")
            rows.append({"raw": ln, "amount": amt, "kind": kind})
        else:
            # try to capture smaller UPI amounts: lines like "UPI/CR ... 250.00"
            # if no numeric data we skip
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # mark Unknowns: if last number is positive and line contains CR treat as deposit
    df.loc[(df["kind"] == "Unknown") & (df["raw"].str.upper().str.contains("CR/|UPI/CR|MOB-IMPS-CR")), "kind"] = "Deposit"
    # else: if unknown and contains DR- treat withdrawal
    df.loc[(df["kind"] == "Unknown") & (df["raw"].str.upper().str.contains("DR-")), "kind"] = "Withdrawal"
    # final fallback: treat as Deposit if raw contains 'CASH' and 'DEPOSIT'
    return df

def call_gpt_classify(texts: List[str], categories: List[str]) -> List[str]:
    """
    Calls OpenAI to classify each transaction into given categories.
    Returns list of category labels.
    Uses batching to stay reasonably fast/cheap.
    """
    labels = []
    # We'll use a single prompt per item (can be batched if desired)
    for t in texts:
        prompt = (
            "You are a helpful assistant that classifies a bank statement transaction line into one of these categories:\n"
            f"{', '.join(categories)}\n\n"
            "For the following transaction line, reply ONLY with the single best category name (exactly as shown above):\n\n"
            f"Transaction: \"{t}\"\n\n"
            "If none match well, reply 'Other'."
        )
        try:
            resp = openai.ChatCompletion.create(
                model="gpt-4o-mini",  # change model if you prefer
                messages=[{"role":"user", "content": prompt}],
                max_tokens=32,
                temperature=0
            )
            lbl = resp["choices"][0]["message"]["content"].strip()
        except Exception as e:
            lbl = "Other"
        labels.append(lbl)
    return labels

# ---------- Streamlit UI ----------
st.title("AI Bank Statement Analyzer (Cloud)")

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("OpenAI model", options=["gpt-4o-mini", "gpt-4o", "gpt-4o-mini-instruct"], index=0)
    st.write("Customize transaction categories (comma-separated). GPT will classify transactions into these categories:")
    default_cats = "Cash Deposit, UPI, NEFT, RTGS, GST/Tax, Supplier Payment, Salary/Payroll, Bank Charges, Interest, Other"
    categories_input = st.text_area("Categories", value=default_cats, height=120)
    categories = [c.strip() for c in categories_input.split(",") if c.strip()]
    st.write("You can edit this list and re-run classification.")
    st.markdown("---")
    st.write("Notes:")
    st.write("- Keep categories short (one or two words works best).")
    st.write("- Model calls cost money; classify fewer rows for lower cost.")

uploaded = st.file_uploader("Upload bank statement PDF", type=["pdf"])
run_classify = st.button("Analyze")  # user triggers

if uploaded and run_classify:
    st.info("Extracting text from PDF...")
    lines = extract_lines_from_pdf(uploaded)
    st.success(f"Extracted {len(lines)} text lines from PDF")

    st.info("Parsing transactions (heuristic)...")
    df = parse_transactions(lines)

    if df.empty:
        st.warning("No transactions parsed by heuristics. Try uploading another statement or check PDF format.")
    else:
        st.write("Preview parsed transactions (first 200 rows):")
        st.dataframe(df.head(200))

        # Show simple totals
        total_deposits = df.loc[df["kind"] == "Deposit", "amount"].sum()
        total_withdrawals = df.loc[df["kind"] == "Withdrawal", "amount"].sum()
        st.metric("Total Deposits", f"₹ {total_deposits:,.2f}")
        st.metric("Total Withdrawals", f"₹ {total_withdrawals:,.2f}")

        # Ask GPT to classify into categories only for rows that are Deposits/Unknown (or user choice)
        to_classify_mask = df["kind"].isin(["Deposit", "Unknown"])
        classify_count = int(to_classify_mask.sum())
        st.write(f"Classifying {classify_count} rows with GPT into custom categories...")
        if classify_count > 0:
            # limit classification to first N to control cost (you can change)
            MAX_CLASSIFY = 500
            classify_idx = df[to_classify_mask].index[:MAX_CLASSIFY]
            texts = df.loc[classify_idx, "raw"].tolist()
            # set model in openai
            openai.api_key = OPENAI_API_KEY
            # call GPT for classification
            labels = []
            with st.spinner("Calling OpenAI for classification (this may take a moment)..."):
                # small batching to avoid huge single calls
                batch_size = 10
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    # call classification per text (cheap low-token prompt)
                    for t in batch_texts:
                        prompt = (
                            "You are a helpful assistant that classifies a bank statement transaction line into one of these categories:\n"
                            f"{', '.join(categories)}\n\n"
                            "For the following transaction line, reply ONLY with the single best category name (exactly as shown above):\n\n"
                            f"Transaction: \"{t}\"\n\n"
                            "If none match well, reply 'Other'."
                        )
                        try:
                            resp = openai.ChatCompletion.create(
                                model=model,
                                messages=[{"role":"user", "content": prompt}],
                                max_tokens=16,
                                temperature=0,
                            )
                            lbl = resp["choices"][0]["message"]["content"].strip()
                        except Exception as e:
                            lbl = "Other"
                        labels.append(lbl)

            # attach labels back to dataframe
            df.loc[classify_idx, "category"] = labels
            st.success("Classification done.")
            st.dataframe(df.loc[classify_idx, ["raw", "amount", "kind", "category"]].head(300))

            # Aggregate by category (deposits only)
            cat_summary = df[df["kind"] == "Deposit"].groupby("category")["amount"].sum().reset_index()
            cat_summary = cat_summary.sort_values(by="amount", ascending=False)
            st.write("Deposit summary by category:")
            st.dataframe(cat_summary)

        # Allow export
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download parsed transactions CSV", data=csv_bytes, file_name="parsed_transactions.csv", mime="text/csv")

        # Simple monthly plot
        if not df.empty:
            st.write("Monthly deposit totals (heuristic):")
            # Try to parse dates from lines if possible
            def extract_date_from_line(ln):
                # common formats dd-mm-yyyy or dd/mm/yyyy or dd-mm-yy
                m = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b", ln)
                if m:
                    s = m.group(1)
                    for fmt in ("%d-%m-%Y","%d/%m/%Y","%d-%m-%y","%d/%m/%y"):
                        try:
                            return datetime.strptime(s, fmt).date()
                        except:
                            pass
                return None

            df["date"] = df["raw"].apply(extract_date_from_line)
            # compute monthly sums where date available
            monthly = (df[df["kind"]=="Deposit"].dropna(subset=["date"]).assign(month=lambda d: d["date"].apply(lambda x: x.replace(day=1)))
                       .groupby("month")["amount"].sum().reset_index())
            if not monthly.empty:
                monthly["month_str"] = monthly["month"].dt.strftime("%Y-%m")
                st.bar_chart(data=monthly.set_index("month_str")["amount"])

st.markdown("---")
st.write("Built with Python, pdfplumber and OpenAI. Customize categories in the left panel. Deploy to Streamlit Cloud by adding OPENAI_API_KEY to secrets.")
