# Company Extractor - LCEL-style Runnable Starter (Python)
# -----------------------------------------------------------------------------
# Project: LSPP AI assignment - company info extractor
# File: company_extractor_starter.py
# Description: Self-contained starter script that implements an LCEL-style Runnable
#              extraction pipeline. It supports both a local regex-based extractor
#              (fast, no API key) and an optional LLM-based extractor (OpenAI
#              compatible) for higher accuracy. Finally, it writes company_info.csv
#              with normalized dates and founders.
# -----------------------------------------------------------------------------
# Requirements (put into requirements.txt):
#   python-dateutil
#   openai   # optional, only if you intend to use an OpenAI-compatible LLM
# -----------------------------------------------------------------------------
# Quick run (local/regression mode):
#   pip install -r requirements.txt
#   python company_extractor_starter.py --input essay.txt
#
# Quick run (LLM boosted extraction):
#   export OPENAI_API_KEY="your_key_here"
#   python company_extractor_starter.py --input essay.txt --use-llm
#
# Notes:
# - If you prefer to use Gemini or another LLM provider, adapt the llm_call() function
#   to match that provider's Python client. The script expects the model to return
#   a strict JSON array of objects (see prompt in llm_extract()).
# - The script implements an LCEL-like Runnable class `CompanyExtractorRunnable` which
#   processes a paragraph and returns a list of companies extracted from it.
# -----------------------------------------------------------------------------

import re
import csv
import json
import argparse
import os
from typing import List, Dict, Any
from dateutil import parser as dateparser
from datetime import datetime

# Optional import for LLM
try:
    import openai
    HAS_OPENAI = True
except Exception:
    HAS_OPENAI = False


# --------------------------- Utilities --------------------------------------

def split_paragraphs(text: str) -> List[str]:
    # Split on double newlines or any blank-line sequences
    parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return parts


def normalize_date_to_iso(date_text: str) -> str:
    """
    Normalizes a free-form date to YYYY-MM-DD.
    Rules:
      - If full date available -> use exact date
      - If only year-month -> use first of month
      - If only year -> use Jan 1 of that year
      - If empty or unparseable -> return empty string
    """
    if not date_text or not date_text.strip():
        return ""
    date_text = date_text.strip()

    # common cleanup
    date_text = date_text.replace('st', '').replace('nd', '').replace('rd', '').replace('th', '')

    # Try to detect a 4-digit year first
    year_match = re.search(r"(19|20)\d{2}", date_text)
    try:
        # dateutil parser is good at many formats
        dt = dateparser.parse(date_text, default=datetime(1900, 1, 1))
        if dt:
            yyyy = dt.year
            mm = dt.month
            dd = dt.day

            # If parsed default used and only year existed, dateutil sets month/day to defaults.
            # We need to detect how specific the input was.
            has_month = re.search(r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|0[1-9]|1[0-2])", date_text, re.I)
            has_day = re.search(r"\b([1-3]?\d)\b", date_text) and (re.search(r"\d{1,2}", date_text).group())

            # Heuristic: if input only contains a year-like token -> return YYYY-01-01
            only_year = re.fullmatch(r"\s*(19|20)\d{2}\s*", date_text)
            if only_year:
                return f"{yyyy:04d}-01-01"

            # If input contains year and month but no day -> YYYY-MM-01
            m_month = re.search(r"(19|20)\d{2}.*(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|0[1-9]|1[0-2])|((Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec).*(19|20)\d{2})", date_text, re.I)
            # Simpler: if there is a month name but no explicit day
            month_names_present = re.search(r"Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec", date_text, re.I)
            day_present = re.search(r"\b([1-3]?\d)[,\s]*(?:19|20)\d{2}\b|\b([1-3]?\d)\b.*(19|20)\d{2}", date_text)

            if month_names_present and not day_present:
                return f"{yyyy:04d}-{mm:02d}-01"

            # Otherwise, return the parsed date (use day if present)
            return f"{yyyy:04d}-{mm:02d}-{dd:02d}"

    except Exception:
        pass

    # Fallbacks
    if year_match:
        return f"{int(year_match.group()):04d}-01-01"

    return ""


# --------------------------- Regex-based extractor -------------------------
# Good fallback for when you don't want to call an LLM.

COMPANY_NAME_PAT = re.compile(r"([A-Z][\w\.&'\- ]{2,}? (?:Corporation|Corp\.|Inc\.|Inc|LLC|Co\.|Company|Group|Technologies|Holdings|Labs|Systems|Systems, LLC|LLP|Ltd\.?|SE|AB)\b)|\b([A-Z][\w\.&'\-]{2,} (?:Corporation|Corp|Inc|LLC|Company|Group|Holdings|Systems|Technologies)\b)", re.I)

def regex_extract(paragraph: str) -> List[Dict[str, Any]]:
    results = []

    # find explicit 'founded' patterns: "X was founded on DATE by PERSON(S)"
    # Common patterns to capture date and founders
    founded_patterns = [
        r"(?P<company>.*?) (?:was|were)? founded on (?P<date>[^,;\n]+?) by (?P<founders>[^.]+)\.",
        r"(?P<company>[A-Z][\w\s\.&'\-]+?) (?:was )?founded (?:(?:on|in) )?(?P<date>[^,;\n]+?) by (?P<founders>[^.]+)\.",
        r"(?P<company>[A-Z][\w\s\.&'\-]+?), founded (?P<date>[^,;\n]+?) by (?P<founders>[^.]+)\.",
    ]

    for pat in founded_patterns:
        for m in re.finditer(pat, paragraph, re.I):
            comp = m.groupdict().get('company')
            date_raw = m.groupdict().get('date')
            founders_raw = m.groupdict().get('founders')
            if comp:
                comp = comp.strip(' ,;\n\t')
                founders = [f.strip() for f in re.split(r"and|,|&|\band\b", founders_raw) if f.strip()]
                results.append({
                    'company_name': comp,
                    'founding_date_raw': date_raw.strip() if date_raw else '',
                    'founders': founders,
                })

    # If none found by that strict pattern, find common "Company (was) founded on DATE by NAME" variations
    if not results:
        # try to find known company name tokens and nearby dates/names
        company_candidates = COMPANY_NAME_PAT.findall(paragraph)
        company_candidates = [c[0] or c[1] for c in company_candidates if c[0] or c[1]]
        # find year-like tokens
        years = re.findall(r"(19|20)\d{2}", paragraph)
        # rough approach: if company candidate and a year in paragraph, attach year
        for comp in company_candidates:
            founders = []
            # try to find 'by <list>' after the company mention
            after_comp = paragraph.split(comp)[-1]
            mby = re.search(r"by ([A-Z][\w\s\.,\-']+(?: and [A-Z][\w\s\.,\-']+)*)", after_comp)
            if mby:
                founders = [s.strip(' ,.') for s in re.split(r",| and | & ", mby.group(1)) if s.strip()]
            # find nearest year
            year_m = re.search(r"(19|20)\d{2}", paragraph)
            date_raw = year_m.group(0) if year_m else ''
            results.append({'company_name': comp.strip(), 'founding_date_raw': date_raw, 'founders': founders})

    # Deduplicate by company name
    seen = set()
    dedup = []
    for r in results:
        name = r['company_name']
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(r)

    return dedup


# --------------------------- LLM-based extractor ---------------------------
# Uses a chat model to return strict JSON output. If you use Gemini or a different
# API, replace llm_call() with the provider-specific implementation.

LLM_PROMPT_TEMPLATE = '''
You are a strict JSON-extractor. Given a paragraph, extract all companies mentioned
and for each company return a JSON object with these fields:
- company_name (string)
- founding_date (string) -> Use ISO format YYYY-MM-DD when possible.
  If only year given, convert to YYYY-01-01. If year+month, convert to YYYY-MM-01.
  If no date available, use empty string "".
- founders (array of strings) -> list of founder full names if present, otherwise empty array []

Return only a JSON array. Do not include any commentary. Example:
[
  {"company_name": "Microsoft Corporation", "founding_date": "1975-04-04", "founders": ["Bill Gates", "Paul Allen"]}
]

Paragraph: """
{paragraph}
"""
'''


def llm_call(prompt: str, max_tokens=800) -> str:
    """
    Minimal OpenAI-compatible wrapper. Requires OPENAI_API_KEY env var and the
    'openai' package. Update for Gemini or other providers accordingly.
    """
    if not HAS_OPENAI:
        raise RuntimeError("openai package not installed. Install it or run in regex mode.")
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment. Set it or run in regex mode.")

    openai.api_key = api_key
    # Use ChatCompletion (this may depend on your openai package version)
    try:
        resp = openai.ChatCompletion.create(
            model=os.getenv('OPENAI_MODEL', 'gpt-4o-mini'),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content
        return text
    except Exception as e:
        raise


def llm_extract(paragraph: str) -> List[Dict[str, Any]]:
    prompt = LLM_PROMPT_TEMPLATE.format(paragraph=paragraph)
    raw = llm_call(prompt)
    # Try to parse JSON strictly
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            # normalize keys
            out = []
            for item in parsed:
                name = item.get('company_name', '').strip()
                date_raw = item.get('founding_date', '')
                founders = item.get('founders', []) or []
                if isinstance(founders, str):
                    # if LLM returned a single string, split heuristically
                    founders = [s.strip() for s in re.split(r",| and | & ", founders) if s.strip()]
                out.append({'company_name': name, 'founding_date_raw': date_raw, 'founders': founders})
            return out
    except json.JSONDecodeError:
        # attempt to extract JSON from the model's output (common when model adds text)
        m = re.search(r"\[\s*\{.*\}\s*\]", raw, re.S)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return [{'company_name': it.get('company_name','').strip(), 'founding_date_raw': it.get('founding_date',''), 'founders': it.get('founders',[])} for it in parsed]
            except Exception:
                pass
    # fallback: return empty
    return []


# --------------------------- LCEL-style Runnable ---------------------------
class CompanyExtractorRunnable:
    """
    A simple LCEL-style Runnable that accepts a paragraph string and returns
    a list of company objects.
    """
    def __init__(self, use_llm: bool = False):
        self.use_llm = use_llm

    def run(self, paragraph: str) -> List[Dict[str, Any]]:
        paragraph = paragraph.strip()
        if not paragraph:
            return []

        if self.use_llm:
            try:
                extracted = llm_extract(paragraph)
                if extracted:
                    return extracted
            except Exception as e:
                print("LLM extraction failed, falling back to regex:", e)

        # regex fallback
        return regex_extract(paragraph)


# --------------------------- CSV Writing ----------------------------------

def write_csv(output_path: str, rows: List[Dict[str, Any]]):
    # Expected header: S.N.,Company Name,Founded in,Founded by
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["S.N.", "Company Name", "Founded in", "Founded by"])
        for i, r in enumerate(rows, start=1):
            founders_field = json.dumps(r.get('founders', []), ensure_ascii=False)
            writer.writerow([i, r.get('company_name', ''), r.get('founding_date', ''), founders_field])


# --------------------------- Orchestration -------------------------------

def process_essay_text(text: str, use_llm: bool = False) -> List[Dict[str, Any]]:
    paragraphs = split_paragraphs(text)
    runnable = CompanyExtractorRunnable(use_llm=use_llm)

    collected = []
    for p in paragraphs:
        extracted = runnable.run(p)
        for e in extracted:
            name = e.get('company_name','').strip()
            raw_date = e.get('founding_date_raw','')
            normalized = normalize_date_to_iso(raw_date)
            founders = e.get('founders', []) or []
            collected.append({'company_name': name, 'founding_date': normalized, 'founders': founders})

    # Deduplicate by lowercase company name, keep first
    seen = set()
    final = []
    for r in collected:
        key = r['company_name'].lower()
        if key in seen or not r['company_name']:
            continue
        seen.add(key)
        final.append(r)

    return final


# --------------------------- CLI -----------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Company info extractor starter (LCEL-style Runnable)')
    parser.add_argument('--input', '-i', required=True, help='Path to essay text file')
    parser.add_argument('--output', '-o', default='company_info.csv', help='CSV output file')
    parser.add_argument('--use-llm', action='store_true', help='Enable LLM extraction (requires OPENAI_API_KEY)')
    args = parser.parse_args()

    with open(args.input, 'r', encoding='utf-8') as f:
        essay = f.read()

    rows = process_essay_text(essay, use_llm=args.use_llm)
    # If some rows have empty founding_date, try to heuristically fill from paragraph (already attempted)
    # Ensure the founding_date field is populated following the assignment's rule about defaulting
    for r in rows:
        if not r['founding_date']:
            # try to see if a year appears in company name line (not ideal) - keep blank if not found
            year_m = re.search(r"(19|20)\d{2}", r['company_name'])
            if year_m:
                r['founding_date'] = f"{year_m.group(0)}-01-01"

    write_csv(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == '__main__':
    main()
