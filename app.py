import os
import io
import re
import json
import time
import smtplib
import datetime
import requests
import pandas as pd
import streamlit as st
from urllib.parse import quote_plus
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Literal, Tuple, Optional, Dict, Set
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from pypdf import PdfReader
from docx import Document
from fpdf import FPDF

st.set_page_config(
    page_title="Academic Curriculum & Discovery Portal",
    page_icon="🎓",
    layout="wide"
)

MODEL_ID = "gemini-3.5-flash-lite"
CATALOG_FILE = "institute_catalog.json"
SUBSCRIBERS_FILE = "student_subscribers.json"
SUBSCRIBED_TIER_LIMIT = 50
GENERAL_TIER_LIMIT = 25

LEVEL_CONFIGS = {
    "All Levels (General)": {
        "article_types": "type:article|review|preprint",
        "chapter_types": "type:book-chapter|book",
        "sort_by": "relevance_score:desc",
        "default_lookback_days": 0,
        "badge_desc": "Balanced Scholarly Mix (Articles, Reviews, Preprints & Books | Relevance-Ranked)",
        "prompt_guide": "Provide a balanced academic query covering core principles and authoritative scholarly literature."
    },
    "Undergraduate": {
        "article_types": "type:review|article",
        "chapter_types": "type:book|book-chapter",
        "sort_by": "cited_by_count:desc",
        "default_lookback_days": 0,
        "badge_desc": "Foundational Overviews & Textbooks (Reviews & Books First | Ranked by Citation Impact)",
        "prompt_guide": "Target foundational concepts, core principles, encyclopedic overviews, and introductory textbook terminology."
    },
    "Postgraduate": {
        "article_types": "type:article|review",
        "chapter_types": "type:book-chapter",
        "sort_by": "relevance_score:desc",
        "default_lookback_days": 2555,
        "badge_desc": "Applied Methodologies & Thesis Literature (Peer-Reviewed Articles & Chapters | Last ~7 Yrs | Relevance-Ranked)",
        "prompt_guide": "Target applied methodologies, theoretical frameworks, experimental design, and specialized graduate-level terms."
    },
    "Researcher/PhD": {
        "article_types": "type:article|preprint",
        "chapter_types": "type:book-chapter",
        "sort_by": "publication_date:desc",
        "default_lookback_days": 1095,
        "badge_desc": "Advanced & Frontier Research (Original Empirical Articles & Preprints Only | Last 3 Yrs | Latest First)",
        "prompt_guide": "Target granular empirical methods, state-of-the-art techniques, novel mechanisms, and specialized frontier research terms."
    }
}

def get_secret(key_name: str, default: str = "") -> str:
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name])
    except Exception:
        pass
    return os.environ.get(key_name, default)

def load_catalog() -> dict:
    if "institute_catalog" not in st.session_state:
        default_cat = {
            "institute_name": "Institutional Library",
            "source_ids": [],
            "issns": [],
            "isbns": [],
            "holdings_records": [],
            "courses": {}
        }
        if os.path.exists(CATALOG_FILE):
            try:
                with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    for k, v in default_cat.items():
                        loaded.setdefault(k, v)
                    st.session_state["institute_catalog"] = loaded
            except Exception:
                st.session_state["institute_catalog"] = default_cat
        else:
            st.session_state["institute_catalog"] = default_cat
    return st.session_state["institute_catalog"]

def save_catalog(catalog: dict):
    st.session_state["institute_catalog"] = catalog
    try:
        with open(CATALOG_FILE, "w", encoding="utf-8") as f:
            json.dump(catalog, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def load_subscribers() -> List[dict]:
    if "student_subscribers" not in st.session_state:
        if os.path.exists(SUBSCRIBERS_FILE):
            try:
                with open(SUBSCRIBERS_FILE, "r", encoding="utf-8") as f:
                    st.session_state["student_subscribers"] = json.load(f)
            except Exception:
                st.session_state["student_subscribers"] = []
        else:
            st.session_state["student_subscribers"] = []
    return st.session_state["student_subscribers"]

def save_subscribers(subs: List[dict]):
    st.session_state["student_subscribers"] = subs
    try:
        with open(SUBSCRIBERS_FILE, "w", encoding="utf-8") as f:
            json.dump(subs, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

def generate_with_retry(client, model, contents, config, max_retries=4):
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )
        except Exception as e:
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                time.sleep(2 ** (attempt + 1))
            else:
                raise
    raise RuntimeError("Gemini server remained busy after multiple retries. Please try again shortly.")

class ChapterQuery(BaseModel):
    chapter_number: str = Field(description="Chapter or module identifier, e.g., 'Module 1'")
    chapter_title: str = Field(description="Title of the chapter or module")
    core_concepts: List[str] = Field(description="3 to 5 key academic concepts covered in this chapter")
    openalex_search_query: str = Field(
        description="Clean academic search query (4 to 7 key technical terms) optimized for OpenAlex"
    )

class SyllabusPlan(BaseModel):
    course_title: str = Field(description="Inferred title of the course")
    chapters: List[ChapterQuery] = Field(description="Ordered list of extracted chapters/modules")

class LaymanQueryPlan(BaseModel):
    interpreted_topic: str = Field(description="Clear academic title summarizing the student's topic")
    inferred_level: str = Field(
        default="",
        description="Academic level inferred from query if mentioned (e.g., 'Undergraduate' for BTech/BSc/1st year, 'Postgraduate' for MTech/MSc, 'Researcher/PhD' for PhD), else empty string"
    )
    plain_english_summary: str = Field(description="2-sentence plain-language overview of what the student is exploring")
    matched_module_note: str = Field(description="Brief note linking to the most relevant syllabus module/section if courses are loaded, else empty string")
    openalex_search_query: str = Field(
        description="Clean academic topic keywords ONLY (exclude dates, years, academic degree names, and publisher names; 3 to 7 technical terms)"
    )
    from_publication_date: str = Field(
        default="",
        description="ISO start date YYYY-MM-DD if the user specified a recency or start date, else empty string"
    )
    to_publication_date: str = Field(
        default="",
        description="ISO end date YYYY-MM-DD if the user specified an upper date bound, else empty string"
    )
    publisher_names: List[str] = Field(
        default_factory=list,
        description="List of canonical publisher names if the user requested specific publishers (e.g., ['Elsevier', 'Springer']), else empty list"
    )

class WorkSectionMapping(BaseModel):
    item_index: int = Field(description="0-based index of the work from the provided list")
    syllabus_section: str = Field(
        description="Exact Course & Module/Section + specific concept this work maps to (e.g., 'Module 2: Supervised Learning — Decision Trees'), or 'General / Supplementary Reading' if outside the listed modules"
    )

class BatchSectionMappingResponse(BaseModel):
    mappings: List[WorkSectionMapping]

def extract_syllabus_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    elif name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type. Please upload PDF, DOCX, or TXT.")

def parse_multiple_subscription_files(uploaded_files, mailto: str) -> Tuple[List[str], List[str], List[str], List[dict], int]:
    issns = set()
    isbns = set()
    holdings_records = []
    total_sheets = 0
    issn_pattern = re.compile(r"\b\d{4}-\d{3}[\dXx]\b")
    isbn_pattern = re.compile(r"\b(?:97[89])?\d{9}[\dXx]\b")

    for f in uploaded_files:
        name = f.name.lower()
        if name.endswith(".csv"):
            dfs = [pd.read_csv(f, dtype=str)]
        else:
            sheets_dict = pd.read_excel(f, sheet_name=None, dtype=str)
            dfs = list(sheets_dict.values())

        total_sheets += len(dfs)
        for df in dfs:
            title_cols = [c for c in df.columns if any(k in str(c).lower() for k in ("title", "journal", "book", "publication", "name"))]
            url_cols = [c for c in df.columns if any(k in str(c).lower() for k in ("url", "link", "http", "access"))]
            id_cols = [c for c in df.columns if any(k in str(c).lower() for k in ("issn", "isbn", "identifier"))]

            for _, row in df.iterrows():
                row_title = ""
                for tc in title_cols:
                    val = str(row.get(tc) or "").strip()
                    if val and val.lower() != "nan":
                        row_title = val
                        break
                row_url = ""
                for uc in url_cols:
                    val = str(row.get(uc) or "").strip()
                    if val.startswith("http"):
                        row_url = val
                        break
                row_id = ""
                for ic in id_cols:
                    val = str(row.get(ic) or "").strip()
                    if val and val.lower() != "nan":
                        row_id = val
                        break
                if row_title:
                    holdings_records.append({
                        "title": row_title,
                        "identifier": row_id,
                        "url": row_url
                    })

            for col in df.columns:
                col_lower = str(col).lower()
                for val in df[col].dropna().astype(str):
                    clean_val = val.strip().upper()
                    for m in issn_pattern.findall(clean_val):
                        issns.add(m)
                    digits_only = re.sub(r"[^0-9X]", "", clean_val)
                    if len(digits_only) == 8 and ("issn" in col_lower or "-" in clean_val):
                        issns.add(f"{digits_only[:4]}-{digits_only[4:]}")
                    elif len(digits_only) in (10, 13):
                        for m in isbn_pattern.findall(digits_only):
                            isbns.add(m)

    source_ids = set()
    issn_list = sorted(list(issns))
    oa_key = get_secret("OPENALEX_API_KEY", "")
    for i in range(0, len(issn_list), 50):
        batch = issn_list[i:i+50]
        url = "https://api.openalex.org/sources"
        params = {
            "filter": f"issn:{'|'.join(batch)}",
            "per-page": 200,
            "mailto": mailto
        }
        if oa_key:
            params["api_key"] = oa_key
        try:
            resp = requests.get(url, params=params, timeout=20)
            if resp.status_code == 200:
                for src in resp.json().get("results", []):
                    short_id = src.get("id", "").split("/")[-1]
                    if short_id:
                        source_ids.add(short_id)
        except Exception:
            pass

    return sorted(list(source_ids)), issn_list, sorted(list(isbns)), holdings_records, total_sheets

def resolve_publisher_ids(publisher_names: List[str], mailto: str) -> Tuple[List[str], List[str], List[str]]:
    resolved_ids = []
    resolved_names = []
    unmatched = []
    oa_key = get_secret("OPENALEX_API_KEY", "")
    for pub_name in publisher_names:
        if not pub_name or not pub_name.strip():
            continue
        try:
            params = {"search": pub_name.strip(), "per-page": 5, "mailto": mailto}
            if oa_key:
                params["api_key"] = oa_key
            resp = requests.get(
                "https://api.openalex.org/publishers",
                params=params,
                timeout=15
            )
            if resp.status_code == 200:
                results = resp.json().get("results", [])
                if results:
                    best = sorted(results, key=lambda x: (x.get("hierarchy_level", 99), -x.get("works_count", 0)))[0]
                    short_id = best.get("id", "").split("/")[-1]
                    canonical = best.get("display_name", pub_name.strip())
                    if short_id and short_id not in resolved_ids:
                        resolved_ids.append(short_id)
                        resolved_names.append(canonical)
                    continue
        except Exception:
            pass
        unmatched.append(pub_name.strip())
    return resolved_ids, resolved_names, unmatched

def resolve_author_entity(author_name: str, mailto: str) -> Tuple[str, str]:
    oa_key = get_secret("OPENALEX_API_KEY", "")
    try:
        params = {"search": author_name.strip(), "per-page": 3, "mailto": mailto}
        if oa_key:
            params["api_key"] = oa_key
        resp = requests.get("https://api.openalex.org/authors", params=params, timeout=15)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                best = results[0]
                return best.get("id", "").split("/")[-1], best.get("display_name", author_name.strip())
    except Exception:
        pass
    return "", ""

def resolve_source_details(source_title: str, mailto: str) -> Tuple[List[str], Optional[dict]]:
    oa_key = get_secret("OPENALEX_API_KEY", "")
    try:
        params = {"search": source_title.strip(), "per-page": 5, "mailto": mailto}
        if oa_key:
            params["api_key"] = oa_key
        resp = requests.get("https://api.openalex.org/sources", params=params, timeout=15)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                best = results[0]
                sids = [r.get("id", "").split("/")[-1] for r in results if r.get("id")]
                best_sid = best.get("id", "").split("/")[-1]
                all_issns = [x.upper() for x in (best.get("issn") or []) if x]
                if best.get("issn_l"):
                    all_issns.append(best.get("issn_l").upper())
                meta = {
                    "source_id": best_sid,
                    "all_source_ids": sids,
                    "display_name": best.get("display_name", source_title.strip()),
                    "type": best.get("type", "journal"),
                    "publisher": best.get("host_organization_name") or "Academic Publisher",
                    "issn_l": best.get("issn_l") or "",
                    "all_issns": sorted(list(set(all_issns))),
                    "homepage_url": best.get("homepage_url") or "",
                    "openalex_url": best.get("id") or "",
                    "is_oa": bool(best.get("is_oa")),
                    "works_count": best.get("works_count", 0)
                }
                return sids, meta
    except Exception:
        pass
    return [], None

def check_source_subscription_status(query_text: str, source_meta: Optional[dict], catalog: dict) -> dict:
    sub_sids = set(catalog.get("source_ids", []))
    sub_issns = {x.upper() for x in catalog.get("issns", [])}
    sub_isbns = {re.sub(r"[^0-9X]", "", x.upper()) for x in catalog.get("isbns", []) if x}
    q_clean = query_text.strip().lower()
    q_digits = re.sub(r"[^0-9X]", "", query_text.strip().upper())

    matched_record = None
    for rec in catalog.get("holdings_records", []):
        rec_title = (rec.get("title") or "").strip().lower()
        rec_id = re.sub(r"[^0-9X]", "", (rec.get("identifier") or "").upper())
        if rec_title and (q_clean == rec_title or q_clean in rec_title or (source_meta and source_meta["display_name"].lower() == rec_title)):
            matched_record = rec
            break
        if q_digits and len(q_digits) in (8, 10, 13) and rec_id and q_digits in rec_id:
            matched_record = rec
            break

    is_subscribed = False
    if source_meta:
        if source_meta.get("source_id") in sub_sids:
            is_subscribed = True
        elif any(sid in sub_sids for sid in source_meta.get("all_source_ids", [])):
            is_subscribed = True
        elif any(isn in sub_issns for isn in source_meta.get("all_issns", [])):
            is_subscribed = True

    if q_digits in sub_isbns or query_text.strip().upper() in sub_issns:
        is_subscribed = True
    if matched_record:
        is_subscribed = True

    direct_link = ""
    if matched_record and matched_record.get("url"):
        direct_link = matched_record["url"]
    elif source_meta and source_meta.get("homepage_url"):
        direct_link = source_meta["homepage_url"]
    elif source_meta and source_meta.get("openalex_url"):
        direct_link = source_meta["openalex_url"]

    return {
        "is_subscribed": is_subscribed,
        "direct_link": direct_link,
        "matched_record": matched_record
    }

def _query_openalex(
    search_query: str,
    filters: List[str],
    per_page: int,
    mailto: str,
    page: int = 1,
    sort_by: str = "relevance_score:desc"
) -> List[dict]:
    base_url = "https://api.openalex.org/works"
    effective_sort = sort_by
    if not search_query.strip() and effective_sort == "relevance_score:desc":
        effective_sort = "cited_by_count:desc"

    params = {
        "filter": ",".join(filters),
        "sort": effective_sort,
        "per-page": per_page,
        "page": page,
        "mailto": mailto
    }
    if search_query.strip():
        params["search"] = search_query.strip()

    oa_key = get_secret("OPENALEX_API_KEY", "")
    if oa_key:
        params["api_key"] = oa_key

    for attempt in range(3):
        resp = requests.get(base_url, params=params, timeout=25)
        if resp.status_code == 200:
            cleaned = []
            for w in resp.json().get("results", []):
                primary_loc = w.get("primary_location") or {}
                source = primary_loc.get("source") or {}
                oa_info = w.get("open_access") or {}
                authors = [
                    a.get("author", {}).get("display_name", "")
                    for a in (w.get("authorships") or [])[:3]
                ]
                publisher_display = source.get("host_organization_name") or primary_loc.get("raw_source_name") or "Unknown / Book Imprint"
                doi_val = w.get("doi") or ""
                src_short_id = (source.get("id") or "").split("/")[-1]
                all_src_issns = [x.upper() for x in (source.get("issn") or []) if x]
                if source.get("issn_l"):
                    all_src_issns.append(source.get("issn_l").upper())

                cleaned.append({
                    "openalex_id": w.get("id", ""),
                    "_source_id": src_short_id,
                    "_all_issns": all_src_issns,
                    "title": w.get("display_name", "Untitled"),
                    "syllabus_section": "—",
                    "publisher_match": "All Publishers",
                    "publication_date": w.get("publication_date", ""),
                    "year": w.get("publication_year", ""),
                    "publisher": publisher_display,
                    "venue": source.get("display_name") or primary_loc.get("raw_source_name") or "Book / Monograph",
                    "issn_l": source.get("issn_l") or "",
                    "type": w.get("type", ""),
                    "authors": ", ".join(filter(None, authors)) or "Unknown",
                    "citations": w.get("cited_by_count", 0),
                    "is_oa": "Yes" if oa_info.get("is_oa") else "No",
                    "doi": doi_val,
                    "url": oa_info.get("oa_url") or primary_loc.get("pdf_url") or doi_val or ""
                })
            return cleaned
        elif resp.status_code == 429:
            st.session_state["last_openalex_error"] = f"OpenAlex rate limit reached (HTTP 429): {resp.text[:180]}"
            time.sleep(2 ** attempt)
        else:
            st.session_state["last_openalex_error"] = f"OpenAlex HTTP {resp.status_code}: {resp.text[:180]}"
            break
    return []

def _matches_subscribed_catalog(
    item: dict,
    source_id_set: Set[str],
    issn_set: Set[str]
) -> bool:
    if item.get("_source_id") and item["_source_id"] in source_id_set:
        return True
    for issn_val in item.get("_all_issns", []):
        if issn_val in issn_set:
            return True
    return False

PUBLISHER_DOI_PREFIXES = {
    "elsevier": ("10.1016/", "10.1017/s", "10.1053/", "10.1067/"),
    "springer": ("10.1007/", "10.1057/", "10.1186/", "10.1038/", "10.1365/"),
    "wiley": ("10.1002/", "10.1111/"),
    "ieee": ("10.1109/",),
    "taylor": ("10.1080/", "10.1201/", "10.4324/"),
    "oxford": ("10.1093/",),
    "cambridge": ("10.1017/",),
    "sage": ("10.1177/",),
    "royal society of chemistry": ("10.1039/",),
    "american chemical society": ("10.1021/",),
    "aaas": ("10.1126/",)
}

def _item_belongs_to_requested_publishers(item: dict, publisher_names: List[str]) -> bool:
    if not publisher_names:
        return True
    pub_text = f"{item.get('publisher', '')} {item.get('venue', '')}".lower()
    doi_text = (item.get("doi") or "").lower()

    for req_pub in publisher_names:
        key = req_pub.strip().lower()
        if not key:
            continue
        if key in pub_text:
            return True
        for prefix_key, prefixes in PUBLISHER_DOI_PREFIXES.items():
            if prefix_key in key or key in prefix_key:
                if any(p in doi_text for p in prefixes):
                    return True
    return False

def _fetch_chapters_with_transparent_fallback(
    search_query: str,
    base_chap_filters: List[str],
    pub_filters: List[str],
    publisher_names: List[str],
    per_page: int,
    mailto: str,
    page: int = 1,
    sort_by: str = "relevance_score:desc"
) -> Tuple[List[dict], int, int]:
    if not pub_filters or not publisher_names:
        items = _query_openalex(search_query, base_chap_filters, per_page, mailto, page=page, sort_by=sort_by)
        for it in items:
            it["publisher_match"] = "All Publishers"
        return items[:per_page], len(items[:per_page]), 0

    results = _query_openalex(search_query, base_chap_filters + pub_filters, per_page, mailto, page=page, sort_by=sort_by)
    for it in results:
        it["publisher_match"] = "Verified Requested Publisher"
    seen = {r["openalex_id"] for r in results}

    for pub_name in publisher_names:
        if len(results) >= per_page:
            break
        raw_src_items = _query_openalex(
            search_query,
            base_chap_filters + [f"primary_location.raw_source_name.search:{pub_name}"],
            per_page,
            mailto,
            page=page,
            sort_by=sort_by
        )
        for item in raw_src_items:
            if item["openalex_id"] not in seen and _item_belongs_to_requested_publishers(item, publisher_names):
                item["publisher_match"] = "Verified Requested Publisher"
                seen.add(item["openalex_id"])
                results.append(item)
                if len(results) >= per_page:
                    break

    exact_count = len(results)
    fallback_count = 0

    if len(results) < per_page:
        broad_items = _query_openalex(search_query, base_chap_filters, per_page, mailto, page=page, sort_by=sort_by)
        for item in broad_items:
            if item["openalex_id"] not in seen:
                if _item_belongs_to_requested_publishers(item, publisher_names):
                    item["publisher_match"] = "Verified Requested Publisher"
                    exact_count += 1
                else:
                    item["publisher_match"] = "Fallback: Other Publisher (Sparse OpenAlex Chapter Index)"
                    fallback_count += 1
                seen.add(item["openalex_id"])
                results.append(item)
                if len(results) >= per_page:
                    break

    return results[:per_page], exact_count, fallback_count

def fetch_articles_and_chapters(
    search_query: str,
    student_level: str,
    tier: Literal["subscribed", "open_access", "whole_openalex"],
    source_ids: List[str],
    issns: List[str],
    isbns: List[str],
    mailto: str,
    from_date: str = "",
    to_date: str = "",
    publisher_ids: Optional[List[str]] = None,
    publisher_names: Optional[List[str]] = None,
    extra_openalex_filters: Optional[List[str]] = None,
    bypass_level_restrictions: bool = False
) -> Tuple[List[dict], List[dict], dict]:
    lvl_cfg = LEVEL_CONFIGS.get(student_level, LEVEL_CONFIGS["All Levels (General)"])
    if bypass_level_restrictions:
        article_types = "type:article|review|preprint"
        chapter_types = "type:book-chapter|book"
        sort_by = "relevance_score:desc"
        effective_from = from_date
    else:
        article_types = lvl_cfg["article_types"]
        chapter_types = lvl_cfg["chapter_types"]
        sort_by = lvl_cfg["sort_by"]
        effective_from = from_date
        if not effective_from and lvl_cfg["default_lookback_days"] > 0:
            effective_from = (datetime.date.today() - datetime.timedelta(days=lvl_cfg["default_lookback_days"])).isoformat()

    date_filters = []
    if effective_from and re.match(r"^\d{4}-\d{2}-\d{2}$", effective_from):
        date_filters.append(f"from_publication_date:{effective_from}")
    if to_date and re.match(r"^\d{4}-\d{2}-\d{2}$", to_date):
        date_filters.append(f"to_publication_date:{to_date}")

    pub_filters = []
    if publisher_ids:
        pub_filters.append(f"primary_location.source.host_organization_lineage:{'|'.join(publisher_ids)}")

    custom_filters = extra_openalex_filters or []
    all_extra_filters = date_filters + pub_filters + custom_filters
    pub_names_list = publisher_names or []
    chap_stats = {"exact": 0, "fallback": 0}

    if tier == "subscribed":
        target_limit = SUBSCRIBED_TIER_LIMIT
        if not source_ids and not issns:
            return [], [], chap_stats
        articles, chapters = [], []
        seen_a, seen_c = set(), set()

        if 0 < len(source_ids) <= 250:
            for i in range(0, len(source_ids), 50):
                if len(articles) >= target_limit and len(chapters) >= target_limit:
                    break
                sid_batch = source_ids[i:i+50]
                sub_filter = f"primary_location.source.id:{'|'.join(sid_batch)}"
                if len(articles) < target_limit:
                    for item in _query_openalex(search_query, [article_types, sub_filter] + all_extra_filters, target_limit - len(articles), mailto, sort_by=sort_by):
                        if item["openalex_id"] not in seen_a:
                            item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "Subscribed Holding"
                            seen_a.add(item["openalex_id"])
                            articles.append(item)
                if len(chapters) < target_limit:
                    for item in _query_openalex(search_query, [chapter_types, sub_filter] + all_extra_filters, target_limit - len(chapters), mailto, sort_by=sort_by):
                        if item["openalex_id"] not in seen_c:
                            item["publisher_match"] = "Subscribed Series / Source"
                            seen_c.add(item["openalex_id"])
                            chapters.append(item)

        if len(source_ids) > 250 or (not source_ids and issns):
            source_id_set = set(source_ids)
            issn_set = {x.upper() for x in issns}

            for pg in (1, 2, 3, 4):
                if len(articles) >= target_limit:
                    break
                pool_a = _query_openalex(search_query, [article_types] + all_extra_filters, 200, mailto, page=pg, sort_by=sort_by)
                if not pool_a:
                    break
                for item in pool_a:
                    if item["openalex_id"] not in seen_a and _matches_subscribed_catalog(item, source_id_set, issn_set):
                        item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "Subscribed Holding"
                        seen_a.add(item["openalex_id"])
                        articles.append(item)
                        if len(articles) >= target_limit:
                            break

            for pg in (1, 2, 3, 4):
                if len(chapters) >= target_limit:
                    break
                pool_c = _query_openalex(search_query, [chapter_types] + all_extra_filters, 200, mailto, page=pg, sort_by=sort_by)
                if not pool_c:
                    break
                for item in pool_c:
                    if item["openalex_id"] not in seen_c and _matches_subscribed_catalog(item, source_id_set, issn_set):
                        item["publisher_match"] = "Subscribed Series / Source"
                        seen_c.add(item["openalex_id"])
                        chapters.append(item)
                        if len(chapters) >= target_limit:
                            break

        chapters = chapters[:target_limit]
        chap_stats["exact"] = len(chapters)
        chap_stats["fallback"] = 0
        return articles[:target_limit], chapters, chap_stats

    target_limit = GENERAL_TIER_LIMIT
    if tier == "open_access":
        if custom_filters:
            articles = _query_openalex(
                search_query, [article_types, "is_oa:true"] + all_extra_filters, target_limit, mailto, sort_by=sort_by
            )
            for item in articles:
                item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
        else:
            doaj_art = _query_openalex(
                search_query, [article_types, "is_oa:true", "primary_location.source.is_in_doaj:true"] + all_extra_filters, target_limit, mailto, sort_by=sort_by
            )
            core_art = _query_openalex(
                search_query, [article_types, "is_oa:true", "primary_location.source.is_core:true"] + all_extra_filters, target_limit, mailto, sort_by=sort_by
            )
            seen_a, articles = set(), []
            for item in doaj_art + core_art:
                if item["openalex_id"] not in seen_a:
                    item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
                    seen_a.add(item["openalex_id"])
                    articles.append(item)
        chapters, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
            search_query, [chapter_types, "is_oa:true"] + date_filters + custom_filters, pub_filters, pub_names_list, target_limit, mailto, sort_by=sort_by
        )
        chap_stats = {"exact": ex_c, "fallback": fb_c}
        return articles[:target_limit], chapters[:target_limit], chap_stats

    articles = _query_openalex(search_query, [article_types] + all_extra_filters, target_limit, mailto, sort_by=sort_by)
    for item in articles:
        item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
    chapters, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
        search_query, [chapter_types] + date_filters + custom_filters, pub_filters, pub_names_list, target_limit, mailto, sort_by=sort_by
    )
    chap_stats = {"exact": ex_c, "fallback": fb_c}
    return articles[:target_limit], chapters[:target_limit], chap_stats

def annotate_results_with_syllabus_sections(
    client,
    items: List[dict],
    courses_dict: Dict[str, list],
    selected_course: str
):
    if not items or not courses_dict:
        return

    if selected_course != "All Courses / General Search" and selected_course in courses_dict:
        target_courses = {selected_course: courses_dict[selected_course]}
        include_course_prefix = False
    else:
        target_courses = courses_dict
        include_course_prefix = True

    syllabus_lines = []
    for c_name, mods in target_courses.items():
        for m in mods:
            prefix = f"[{c_name}] " if include_course_prefix else ""
            syllabus_lines.append(f"- {prefix}{m['label']} (Key concepts: {', '.join(m['concepts'])})")
    syllabus_ref = "\n".join(syllabus_lines[:80])

    unique_titles = []
    title_to_idx = {}
    for it in items:
        t = it["title"]
        if t not in title_to_idx:
            title_to_idx[t] = len(unique_titles)
            unique_titles.append(t)

    mapped_labels = {}
    for start in range(0, len(unique_titles), 60):
        batch = unique_titles[start:start+60]
        numbered_titles = "\n".join(f"{i}: {title}" for i, title in enumerate(batch))
        prompt = f"""
        Map each academic work title below to the SINGLE most relevant Syllabus Module / Section and specific concept from the curriculum list.
        Format each mapping concisely as: "<Module/Section> — <Specific Concept>" (include the [Course Name] prefix if present in the curriculum list).
        If a title does not fit any listed module, label it "General / Supplementary Reading".

        CURRICULUM MODULES & CONCEPTS:
        {syllabus_ref}

        ACADEMIC WORKS TO MAP:
        {numbered_titles}
        """
        try:
            resp = generate_with_retry(
                client=client,
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchSectionMappingResponse,
                    temperature=0.1
                )
            )
            parsed = BatchSectionMappingResponse.model_validate_json(resp.text)
            for m in parsed.mappings:
                if 0 <= m.item_index < len(batch):
                    mapped_labels[batch[m.item_index]] = m.syllabus_section
        except Exception:
            pass

    for it in items:
        if it["title"] in mapped_labels:
            it["syllabus_section"] = mapped_labels[it["title"]]

def _safe_latin1(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "*", "\u2026": "..."
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", errors="ignore").decode("latin-1")

def build_clickable_infographic_pdf(
    institute_name: str,
    bulletin_title: str,
    period_label: str,
    portal_url: str,
    sections: List[Tuple[str, tuple, List[dict]]],
    custom_note: str = ""
) -> bytes:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_fill_color(20, 52, 92)
    pdf.rect(0, 0, 210, 44, style="F")
    pdf.set_xy(12, 8)
    pdf.set_text_color(173, 216, 230)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 5, _safe_latin1(f"{institute_name.upper()}  |  {period_label.upper()}"), ln=True)

    pdf.set_x(12)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(186, 7.5, _safe_latin1(bulletin_title))

    if custom_note:
        pdf.set_x(12)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(230, 240, 255)
        pdf.cell(0, 5, _safe_latin1(custom_note[:115]), ln=True)

    total_featured = sum(len(items) for _, _, items in sections)
    pdf.set_y(48)
    cards = [
        ("TOTAL CURATED READINGS", f"{total_featured} Direct Links", (232, 242, 254), (20, 52, 92)),
        ("ACTIVE SECTIONS", f"{sum(1 for _, _, items in sections if items)} Categories", (232, 248, 238), (22, 101, 52)),
        ("DISCOVERY PORTAL", "Click to Search Live ->", (254, 243, 199), (146, 64, 14)),
    ]
    x_pos = 12
    for idx, (lbl, val, bg, fg) in enumerate(cards):
        pdf.set_fill_color(*bg)
        pdf.rect(x_pos, 48, 60, 16, style="F")
        pdf.set_xy(x_pos + 3, 50)
        pdf.set_text_color(*fg)
        pdf.set_font("Helvetica", "B", 7.5)
        pdf.cell(54, 4, _safe_latin1(lbl), ln=True)
        pdf.set_x(x_pos + 3)
        pdf.set_font("Helvetica", "B", 10)
        link_target = portal_url if (idx == 2 and portal_url) else ""
        pdf.cell(54, 6, _safe_latin1(val), link=link_target)
        x_pos += 63

    pdf.set_y(69)

    for heading, badge_rgb, items in sections:
        if not items:
            continue
        if pdf.get_y() > 250:
            pdf.add_page()
        pdf.set_fill_color(*badge_rgb)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_x(12)
        pdf.cell(186, 7.5, _safe_latin1(f"  {heading}"), ln=True, fill=True)
        pdf.ln(2)

        for idx, it in enumerate(items, 1):
            if pdf.get_y() > 262:
                pdf.add_page()
            y_start = pdf.get_y()
            pdf.set_fill_color(248, 250, 252)
            pdf.rect(12, y_start, 186, 20, style="F")

            title_txt = _safe_latin1(f"{idx}. {it.get('title', 'Untitled')[:105]}")
            target_link = it.get("url") or it.get("doi") or portal_url or ""

            pdf.set_xy(15, y_start + 2)
            pdf.set_text_color(15, 23, 42)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(145, 5, title_txt, link=target_link)

            if target_link:
                pdf.set_fill_color(*badge_rgb)
                pdf.set_text_color(255, 255, 255)
                pdf.set_font("Helvetica", "B", 7.5)
                pdf.set_xy(163, y_start + 2.2)
                pdf.cell(32, 5.5, "OPEN PAPER ->", align="C", fill=True, link=target_link)

            meta = f"{it.get('publisher', '')} | {it.get('venue', '')[:42]} ({it.get('year', '')}) | Section: {it.get('syllabus_section', 'General')[:45]}"
            pdf.set_xy(15, y_start + 8.5)
            pdf.set_text_color(71, 85, 105)
            pdf.set_font("Helvetica", "", 8)
            pdf.cell(180, 4.5, _safe_latin1(meta))

            doi_display = it.get("doi") or it.get("url") or ""
            if doi_display:
                pdf.set_xy(15, y_start + 13.5)
                pdf.set_text_color(29, 78, 216)
                pdf.set_font("Helvetica", "U", 7.5)
                pdf.cell(180, 4.5, _safe_latin1(doi_display[:95]), link=target_link)

            pdf.set_y(y_start + 22)
        pdf.ln(2)

    if portal_url:
        pdf.ln(3)
        pdf.set_fill_color(241, 245, 249)
        pdf.set_text_color(20, 52, 92)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_x(12)
        pdf.cell(186, 8, _safe_latin1(f"Explore full syllabus-mapped reading lists anytime: {portal_url}"), align="C", fill=True, link=portal_url)

    return bytes(pdf.output())

def build_clickable_html_bulletin(
    institute_name: str,
    bulletin_title: str,
    period_label: str,
    portal_url: str,
    sections: List[Tuple[str, str, List[dict]]],
    custom_note: str = "",
    magic_report_url: str = ""
) -> str:
    def render_cards(items: List[dict], accent_hex: str) -> str:
        blocks = []
        for idx, it in enumerate(items, 1):
            link = it.get("url") or it.get("doi") or portal_url or "#"
            sec = it.get("syllabus_section") or "Curriculum Reading"
            blocks.append(f"""
            <div style="background:#f8fafc;border-left:4px solid {accent_hex};padding:12px 14px;margin-bottom:10px;border-radius:6px;">
              <div style="font-size:14px;font-weight:700;color:#0f172a;margin-bottom:4px;">
                <a href="{link}" target="_blank" style="color:#0f172a;text-decoration:none;">{idx}. {it.get('title', 'Untitled')}</a>
              </div>
              <div style="font-size:12px;color:#475569;margin-bottom:6px;">
                <strong>{it.get('publisher', '')}</strong> &bull; {it.get('venue', '')} ({it.get('year', '')}) &bull; <em>{sec}</em>
              </div>
              <a href="{link}" target="_blank" style="display:inline-block;background:{accent_hex};color:#ffffff;font-size:11px;font-weight:700;padding:5px 11px;border-radius:4px;text-decoration:none;">
                Read Full Text / DOI &rarr;
              </a>
            </div>
            """)
        return "\n".join(blocks)

    sections_html = []
    for heading, accent_hex, items in sections:
        if not items:
            continue
        sections_html.append(f"""
        <h3 style="color:{accent_hex};font-size:15px;border-bottom:2px solid #e2e8f0;padding-bottom:6px;margin-top:18px;">
          {heading}
        </h3>
        {render_cards(items, accent_hex)}
        """)

    note_html = f"<p style='margin:6px 0 0 0;font-size:13px;color:#dbeafe;'>{custom_note}</p>" if custom_note else ""
    primary_cta = magic_report_url or portal_url
    cta_label = "📊 Generate Single-Sheet Report for All Syllabus Sections &rarr;" if magic_report_url else "Open Live Academic Discovery Portal &rarr;"
    cta_html = (
        f"<div style='text-align:center;margin-top:20px;'>"
        f"<a href='{primary_cta}' target='_blank' style='background:#14345c;color:#ffffff;padding:12px 22px;border-radius:6px;font-weight:700;font-size:13px;text-decoration:none;display:inline-block;'>"
        f"{cta_label}</a></div>"
        if primary_cta else ""
    )

    return f"""
    <div style="font-family:Arial,Helvetica,sans-serif;max-width:680px;margin:0 auto;border:1px solid #e2e8f0;border-radius:10px;overflow:hidden;background:#ffffff;">
      <div style="background:linear-gradient(135deg,#14345c,#1e4e8c);padding:22px 24px;color:#ffffff;">
        <div style="font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#93c5fd;font-weight:700;">
          {institute_name} &bull; {period_label}
        </div>
        <h2 style="margin:6px 0 0 0;font-size:21px;line-height:1.3;">{bulletin_title}</h2>
        {note_html}
      </div>
      <div style="padding:14px 24px 22px 24px;">
        {''.join(sections_html)}
        {cta_html}
      </div>
    </div>
    """

def send_html_digest_email(
    recipient_email: str,
    subject: str,
    html_body: str,
    smtp_host: str,
    smtp_port: int,
    smtp_user: str,
    smtp_pass: str
):
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = recipient_email
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20) as server:
        server.login(smtp_user, smtp_pass)
        server.sendmail(smtp_user, [recipient_email], msg.as_string())

def build_magic_course_report_url(portal_url: str, course_name: str, student_level: str) -> str:
    if not portal_url:
        return ""
    base = portal_url.rstrip("/")
    return f"{base}/?course={quote_plus(course_name)}&level={quote_plus(student_level)}&auto_report=1"

def generate_course_weekly_digest_html(
    institute_name: str,
    course_name: str,
    student_level: str,
    portal_url: str,
    catalog: dict,
    mailto: str
) -> str:
    mods = catalog.get("courses", {}).get(course_name, [])
    source_ids = catalog.get("source_ids", [])
    issns = catalog.get("issns", [])
    isbns = catalog.get("isbns", [])
    from_date = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()

    sub_picks, oa_picks, global_picks = [], [], []
    seen_ids = set()

    for m in mods[:5]:
        s_arts, s_chaps, _ = fetch_articles_and_chapters(
            search_query=m["query"],
            student_level=student_level,
            tier="subscribed",
            source_ids=source_ids,
            issns=issns,
            isbns=isbns,
            mailto=mailto,
            from_date=from_date
        )
        for it in (s_arts[:1] + s_chaps[:1]):
            if it["openalex_id"] not in seen_ids:
                it["syllabus_section"] = m["label"]
                seen_ids.add(it["openalex_id"])
                sub_picks.append(it)

        o_arts, o_chaps, _ = fetch_articles_and_chapters(
            search_query=m["query"],
            student_level=student_level,
            tier="open_access",
            source_ids=source_ids,
            issns=issns,
            isbns=isbns,
            mailto=mailto,
            from_date=from_date
        )
        for it in (o_arts[:1] + o_chaps[:1]):
            if it["openalex_id"] not in seen_ids:
                it["syllabus_section"] = m["label"]
                seen_ids.add(it["openalex_id"])
                oa_picks.append(it)

        g_arts, g_chaps, _ = fetch_articles_and_chapters(
            search_query=m["query"],
            student_level=student_level,
            tier="whole_openalex",
            source_ids=source_ids,
            issns=issns,
            isbns=isbns,
            mailto=mailto,
            from_date=from_date
        )
        for it in (g_arts[:1] + g_chaps[:1]):
            if it["openalex_id"] not in seen_ids:
                it["syllabus_section"] = m["label"]
                seen_ids.add(it["openalex_id"])
                global_picks.append(it)

    digest_sections = [
        ("🏛️ Institutional Subscribed Highlights", "#14345c", sub_picks[:6]),
        ("🔓 Open Access & Free Full-Text Highlights", "#166534", oa_picks[:6]),
        ("🌐 Global OpenAlex Research & Book Chapter Highlights", "#7c2d12", global_picks[:6]),
    ]

    magic_link = build_magic_course_report_url(portal_url, course_name, student_level)

    return build_clickable_html_bulletin(
        institute_name=institute_name,
        bulletin_title=f"Weekly Syllabus Digest: {course_name}",
        period_label=f"Automated Weekly Curriculum Alert ({student_level})",
        portal_url=portal_url,
        sections=digest_sections,
        custom_note="Click any title below or click the button at the bottom to auto-generate your single-sheet report for all syllabus sections.",
        magic_report_url=magic_link
    )

catalog = load_catalog()
subscribers_list = load_subscribers()
secret_api_key = get_secret("GEMINI_API_KEY", "")
admin_passcode = get_secret("ADMIN_PASSWORD", "admin123")
mailto = get_secret("OPENALEX_EMAIL", "library@university.edu")
openalex_api_key = get_secret("OPENALEX_API_KEY", "")
default_portal_url = get_secret("PORTAL_URL", "")
smtp_host = get_secret("SMTP_HOST", "smtp.gmail.com")
smtp_port = int(get_secret("SMTP_PORT", "465"))
smtp_user = get_secret("SMTP_USER", "")
smtp_pass = get_secret("SMTP_PASSWORD", "")

qp = st.query_params
url_course = qp.get("course", "")
url_level = qp.get("level", "")
auto_run_from_link = qp.get("auto_report", "") == "1"

with st.sidebar:
    st.header("🏛️ Institutional Status")
    st.markdown(f"**Institute:** {catalog.get('institute_name', 'Institutional Library')}")
    journal_display_count = max(len(catalog.get("source_ids", [])), len(catalog.get("issns", [])))
    st.caption(
        f"• **Subscribed Journals:** {journal_display_count:,}\n"
        f"• **Subscribed ISBNs:** {len(catalog.get('isbns', [])):,}\n"
        f"• **Loaded Courses:** {len(catalog.get('courses', {}))}\n"
        f"• **Weekly Digest Subscribers:** {len(subscribers_list)}"
    )

    if not secret_api_key:
        st.divider()
        api_key = st.text_input("Gemini API Key", type="password", help="Required if not saved in Streamlit Secrets")
    else:
        api_key = secret_api_key

    st.divider()
    with st.expander("🔐 Librarian / Admin Setup", expanded=False):
        entered_pass = st.text_input("Enter Librarian Passcode", type="password")
        if entered_pass == admin_passcode:
            st.success("Librarian Mode Unlocked")

            inst_name = st.text_input("Institute Name", value=catalog.get("institute_name", "Institutional Library"))
            if inst_name != catalog.get("institute_name"):
                catalog["institute_name"] = inst_name
                save_catalog(catalog)

            st.subheader("1. Subscribed Holdings (Multi-File & Multi-Sheet)")
            sub_files = st.file_uploader(
                "Upload Subscribed ISSNs / ISBNs (CSV, XLSX, XLS)",
                type=["csv", "xlsx", "xls"],
                accept_multiple_files=True,
                key="admin_sub_files"
            )
            if st.button("Process & Save Subscribed Holdings", use_container_width=True) and sub_files:
                with st.spinner("Scanning all files, sheets, and resolving ISSNs/ISBNs..."):
                    new_sids, new_issns, new_isbns, new_records, sheet_cnt = parse_multiple_subscription_files(sub_files, mailto)
                    catalog["source_ids"] = sorted(list(set(catalog.get("source_ids", []) + new_sids)))
                    catalog["issns"] = sorted(list(set(catalog.get("issns", []) + new_issns)))
                    catalog["isbns"] = sorted(list(set(catalog.get("isbns", []) + new_isbns)))
                    existing_titles = {r.get("title", "").lower() for r in catalog.get("holdings_records", [])}
                    for rec in new_records:
                        if rec["title"].lower() not in existing_titles:
                            catalog.setdefault("holdings_records", []).append(rec)
                            existing_titles.add(rec["title"].lower())
                    save_catalog(catalog)
                tot_j = max(len(catalog["source_ids"]), len(catalog["issns"]))
                st.success(f"Scanned {len(sub_files)} file(s) ({sheet_cnt} sheet(s)). Total: {tot_j:,} journals, {len(catalog['isbns']):,} ISBNs.")

            st.subheader("2. Course Syllabi (Multi-File)")
            syl_files = st.file_uploader(
                "Upload Course Syllabi (PDF, DOCX, TXT)",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
                key="admin_syl_files"
            )
            if st.button("Parse & Add Courses to Portal", use_container_width=True) and syl_files:
                if not api_key:
                    st.error("Gemini API Key is required to parse syllabi.")
                else:
                    client = genai.Client(api_key=api_key)
                    progress_admin = st.progress(0)
                    for idx, sf in enumerate(syl_files):
                        with st.spinner(f"Parsing {sf.name}..."):
                            raw_txt = extract_syllabus_text(sf)
                            p = f"""
                            Analyze this academic syllabus and extract each chapter or module.
                            Generate a clean, high-precision OpenAlex search query (4 to 7 key academic terms) for each module.
                            Avoid generic words like 'module', 'chapter', 'introduction', or 'syllabus'.

                            SYLLABUS TEXT:
                            {raw_txt[:30000]}
                            """
                            resp = generate_with_retry(
                                client=client,
                                model=MODEL_ID,
                                contents=p,
                                config=types.GenerateContentConfig(
                                    response_mime_type="application/json",
                                    response_schema=SyllabusPlan,
                                    temperature=0.2
                                )
                            )
                            plan = SyllabusPlan.model_validate_json(resp.text)
                            catalog["courses"][plan.course_title] = [
                                {
                                    "label": f"{ch.chapter_number}: {ch.chapter_title}",
                                    "concepts": ch.core_concepts,
                                    "query": ch.openalex_search_query
                                }
                                for ch in plan.chapters
                            ]
                        progress_admin.progress((idx + 1) / len(syl_files))
                    save_catalog(catalog)
                    st.success(f"Added {len(syl_files)} course(s) to student dropdown!")

            st.subheader("3. Weekly Student Digest Subscribers")
            st.download_button(
                label="📥 Download Subscribers (.json)",
                data=json.dumps(subscribers_list, indent=2),
                file_name="student_subscribers.json",
                mime="application/json",
                use_container_width=True
            )
            if subscribers_list and st.button("📧 Send Weekly Digest Now (Live Test)", use_container_width=True):
                if not smtp_user or not smtp_pass:
                    st.error("Add SMTP_USER and SMTP_PASSWORD in Streamlit Secrets to send automated emails.")
                else:
                    sent_ok = 0
                    with st.spinner("Generating & emailing weekly syllabus digests..."):
                        for sub in subscribers_list:
                            if sub.get("course") in catalog.get("courses", {}):
                                html_out = generate_course_weekly_digest_html(
                                    institute_name=catalog.get("institute_name", "Institutional Library"),
                                    course_name=sub["course"],
                                    student_level=sub.get("level", "Undergraduate"),
                                    portal_url=default_portal_url,
                                    catalog=catalog,
                                    mailto=mailto
                                )
                                send_html_digest_email(
                                    recipient_email=sub["email"],
                                    subject=f"Weekly Syllabus Reading Digest: {sub['course']}",
                                    html_body=html_out,
                                    smtp_host=smtp_host,
                                    smtp_port=smtp_port,
                                    smtp_user=smtp_user,
                                    smtp_pass=smtp_pass
                                )
                                sent_ok += 1
                    st.success(f"Sent {sent_ok} weekly digest email(s)!")

            st.subheader("4. Backup / Restore Institute Profile")
            st.download_button(
                label="📥 Download Institute Setup (.json)",
                data=json.dumps(catalog, indent=2),
                file_name="institute_catalog.json",
                mime="application/json",
                use_container_width=True
            )
            restore_file = st.file_uploader("Restore Setup (.json)", type=["json"], key="restore_json")
            if restore_file and st.button("Load Backup File", use_container_width=True):
                loaded = json.load(restore_file)
                save_catalog(loaded)
                st.success("Institute catalog restored!")
                st.rerun()

            if st.button("🗑️ Clear All Holdings & Courses", use_container_width=True):
                save_catalog({
                    "institute_name": catalog.get("institute_name", "Institutional Library"),
                    "source_ids": [],
                    "issns": [],
                    "isbns": [],
                    "holdings_records": [],
                    "courses": {}
                })
                st.rerun()
        elif entered_pass:
            st.error("Incorrect passcode.")

st.title("🎓 Academic Curriculum & Discovery Portal")
st.markdown(
    "Search by **plain everyday topic**, **Course Syllabus**, or direct **Bibliographic Lookup** (**DOI**, **Article/Chapter Title**, "
    "**Journal / eBook Source Title**, or **Author Name**) across **Subscribed Holdings**, **Open Access**, and **Global OpenAlex**."
)

with st.expander("📬 Student Weekly Inbox Alert — Subscribe Your Course Syllabus to Your Email", expanded=False):
    st.caption(
        "Select your course uploaded by the library and enter your email address to receive one automated weekly email "
        "with clickable research articles, book chapters, and a 1-click magic link to generate your full single-sheet curriculum report."
    )
    sub_col1, sub_col2, sub_col3, sub_col4 = st.columns([1.4, 1.3, 1.0, 0.9])
    avail_courses = sorted(list(catalog.get("courses", {}).keys()))
    with sub_col1:
        sub_email = st.text_input("Student Email Address", placeholder="student@university.edu", key="sub_email_input")
    with sub_col2:
        sub_course = st.selectbox(
            "Your Course / Syllabus",
            options=avail_courses if avail_courses else ["No courses uploaded yet"],
            key="sub_course_select"
        )
    with sub_col3:
        sub_level = st.selectbox(
            "Academic Level",
            options=["Undergraduate", "Postgraduate", "Researcher/PhD"],
            key="sub_level_select"
        )
    with sub_col4:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Subscribe Weekly", use_container_width=True):
            if not avail_courses:
                st.warning("Ask your librarian to upload a course syllabus first.")
            elif not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", sub_email.strip()):
                st.error("Please enter a valid email address.")
            else:
                updated_subs = [
                    s for s in subscribers_list
                    if not (s.get("email", "").lower() == sub_email.strip().lower() and s.get("course") == sub_course)
                ]
                updated_subs.append({
                    "email": sub_email.strip(),
                    "course": sub_course,
                    "level": sub_level,
                    "subscribed_on": datetime.date.today().isoformat()
                })
                save_subscribers(updated_subs)
                st.success(f"Subscribed **{sub_email.strip()}** to weekly digests for **{sub_course}**!")

level_options = ["All Levels (General)", "Undergraduate", "Postgraduate", "Researcher/PhD"]
default_lvl_idx = level_options.index(url_level) if url_level in level_options else 0

course_options = ["All Courses / General Search"] + sorted(list(catalog.get("courses", {}).keys()))
default_crs_idx = course_options.index(url_course) if url_course in course_options else 0

col_mode, col_lvl, col_crs, col_time = st.columns([1.25, 1.05, 1.25, 0.95])
with col_mode:
    search_mode = st.selectbox(
        "Search Mode",
        options=[
            "Natural Language / Syllabus Topic",
            "DOI Lookup",
            "Article / Chapter Title",
            "Journal / eBook Source Title",
            "Author Name"
        ],
        index=0
    )

with col_lvl:
    student_level = st.selectbox(
        "Academic Level (Optional)",
        options=level_options,
        index=default_lvl_idx
    )

with col_crs:
    selected_course = st.selectbox(
        "Course / Syllabus (Optional)",
        options=course_options,
        index=default_crs_idx
    )

with col_time:
    timeframe_choice = st.selectbox(
        "Publication Timeframe (Optional)",
        options=["Any Year (or Query-Based)", "Last 1 Year", "Last 2 Years", "Last 5 Years"],
        index=0
    )

if selected_course != "All Courses / General Search" and default_portal_url:
    magic_share_url = build_magic_course_report_url(default_portal_url, selected_course, student_level)
    st.info(f"🔗 **1-Click Student Magic Link for `{selected_course}`:** `{magic_share_url}` — Paste this link in any Gmail message to auto-generate a single-sheet Excel report across all syllabus sections on click.")

mode_placeholders = {
    "Natural Language / Syllabus Topic": (
        "Ask your question or enter a topic in simple everyday language (leave blank to load full selected course modules):",
        "e.g., I am a BTech 1st year student, give me content for lithium batteries from last 2 years from Elsevier and Springer only..."
    ),
    "DOI Lookup": (
        "Enter DOI (e.g., 10.1038/s41586-023-06221-2 or https://doi.org/10.1016/...):",
        "10.1038/s41586-023-06221-2"
    ),
    "Article / Chapter Title": (
        "Enter exact or partial Article or Book Chapter Title:",
        "e.g., Attention Is All You Need"
    ),
    "Journal / eBook Source Title": (
        "Enter Journal Name, Book Series, or eBook Title / ISBN (e.g., Nature, Science, Journal of Biological Chemistry):",
        "e.g., Journal of Biological Chemistry"
    ),
    "Author Name": (
        "Enter Researcher / Author Full Name (e.g., Yoshua Bengio, C. N. R. Rao):",
        "e.g., C. N. R. Rao"
    )
}

box_label, box_placeholder = mode_placeholders[search_mode]
layman_question = st.text_area(
    box_label,
    placeholder=box_placeholder,
    height=90
)

should_auto_run = (
    auto_run_from_link
    and selected_course != "All Courses / General Search"
    and not st.session_state.get("auto_ran_url_done", False)
)

if st.button("🚀 Discover Articles & Book Chapters", type="primary", use_container_width=True) or should_auto_run:
    if should_auto_run:
        st.session_state["auto_ran_url_done"] = True

    raw_input = (layman_question or "").strip()
    has_question = bool(raw_input)
    has_course = selected_course != "All Courses / General Search"

    if search_mode != "Natural Language / Syllabus Topic" and not has_question:
        st.error(f"Please enter a value for **{search_mode}** in the box above.")
        st.stop()

    if not has_question and not has_course:
        st.error("Please type a query above, or select a specific Course from the dropdown.")
        st.stop()

    if search_mode == "Natural Language / Syllabus Topic" and has_question and not api_key:
        st.error("Gemini API Key is missing. Please configure GEMINI_API_KEY in Streamlit Secrets or the sidebar.")
        st.stop()

    today_dt = datetime.date.today()
    today_str = today_dt.isoformat()

    ui_from_date = ""
    if timeframe_choice == "Last 1 Year":
        ui_from_date = (today_dt - datetime.timedelta(days=365)).isoformat()
    elif timeframe_choice == "Last 2 Years":
        ui_from_date = (today_dt - datetime.timedelta(days=730)).isoformat()
    elif timeframe_choice == "Last 5 Years":
        ui_from_date = (today_dt - datetime.timedelta(days=1825)).isoformat()

    source_ids = catalog.get("source_ids", [])
    issns = catalog.get("issns", [])
    isbns = catalog.get("isbns", [])
    courses_dict = catalog.get("courses", {})
    search_items = []
    summary_note = None
    active_from_date = ui_from_date
    active_to_date = ""
    resolved_pub_ids = []
    resolved_pub_names = []
    extra_biblio_filters = []
    bypass_level = False
    effective_level = student_level
    level_prompt_guide = LEVEL_CONFIGS[effective_level]["prompt_guide"]
    source_card_payload = None

    if search_mode == "DOI Lookup":
        clean_doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw_input, flags=re.IGNORECASE).strip()
        result_title = f"DOI: {clean_doi}"
        search_items = [(result_title, "")]
        extra_biblio_filters = [f"doi:https://doi.org/{clean_doi}"]
        bypass_level = True
        summary_note = f"Direct exact-match lookup for DOI **`{clean_doi}`** across Subscribed Holdings, Open Access, and Global OpenAlex."

    elif search_mode == "Article / Chapter Title":
        clean_title_q = raw_input.replace(",", " ")
        result_title = f"Title: {raw_input}"
        search_items = [(result_title, "")]
        extra_biblio_filters = [f"title.search:{clean_title_q}"]
        bypass_level = True
        summary_note = f"Direct title search matching **`{raw_input}`** across articles and book chapters."

    elif search_mode == "Journal / eBook Source Title":
        matched_sids, src_meta = resolve_source_details(raw_input, mailto)
        sub_check = check_source_subscription_status(raw_input, src_meta, catalog)

        if not matched_sids and not sub_check["is_subscribed"]:
            st.error(f"Could not find a journal or eBook source matching **'{raw_input}'** in OpenAlex or your Subscribed Holdings.")
            st.stop()

        canonical_src = src_meta["display_name"] if src_meta else (
            sub_check["matched_record"]["title"] if sub_check["matched_record"] else raw_input
        )
        result_title = f"Source: {canonical_src}"
        source_card_payload = {
            "title": canonical_src,
            "meta": src_meta,
            "sub_check": sub_check
        }
        if matched_sids:
            search_items = [(result_title, "")]
            extra_biblio_filters = [f"primary_location.source.id:{'|'.join(matched_sids)}"]
        summary_note = f"Direct Journal / eBook source lookup for **`{canonical_src}`**."

    elif search_mode == "Author Name":
        auth_id, canonical_auth = resolve_author_entity(raw_input, mailto)
        if not auth_id:
            st.error(f"Could not find an author matching **'{raw_input}'** in OpenAlex.")
            st.stop()
        result_title = f"Author: {canonical_auth}"
        search_items = [(result_title, "")]
        extra_biblio_filters = [f"authorships.author.id:{auth_id}"]
        summary_note = f"Showing scholarly articles and book chapters authored by **`{canonical_auth}`** (`{auth_id}`)."

    elif has_question:
        with st.spinner("Interpreting topic, academic level, syllabus alignment, timeframe, and publishers with Gemini..."):
            client = genai.Client(api_key=api_key)
            course_context = ""
            if has_course:
                mods = courses_dict.get(selected_course, [])
                mod_summary = "; ".join(f"{m['label']} ({', '.join(m['concepts'])})" for m in mods)
                course_context = f"\nThe student is enrolled in '{selected_course}' covering: {mod_summary}.\nAnchor the academic search to this course context where relevant and identify which module/section matches."
            elif courses_dict:
                all_mods_preview = []
                for c_name, mods in list(courses_dict.items())[:10]:
                    all_mods_preview.append(f"{c_name}: " + ", ".join(m["label"] for m in mods))
                course_context = "\nLoaded institute courses: " + " | ".join(all_mods_preview)

            prompt = f"""
            Today's date is {today_str}.
            A student (selected dropdown level: {student_level}) asked this query in plain everyday language:
            "{raw_input}"
            {course_context}

            {level_prompt_guide}
            Extract:
            1. openalex_search_query: ONLY the core academic subject keywords (3 to 7 technical terms). DO NOT include dates, years (like 'last 2 years'), degree names (like 'BTech 1st year'), or publisher names inside openalex_search_query.
            2. inferred_level: If the user states their study level in the text (e.g. 'BTech 1st year', 'undergraduate' -> 'Undergraduate'; 'MTech', 'masters' -> 'Postgraduate'; 'PhD' -> 'Researcher/PhD'), return that canonical level; otherwise return empty string.
            3. from_publication_date & to_publication_date: If the user specifies a timeframe (e.g., "last 1 year" -> {(today_dt - datetime.timedelta(days=365)).isoformat()}, "last 2 years" -> {(today_dt - datetime.timedelta(days=730)).isoformat()}, "since 2024" -> "2024-01-01"), return exact YYYY-MM-DD strings. Otherwise return empty strings.
            4. publisher_names: List ALL requested publisher names individually (e.g., for "only from elsevier and springer only" return ["Elsevier", "Springer"]). Return empty list if no publisher is specified.
            5. matched_module_note: If courses are loaded, state which specific Course and Module/Section this question relates to.
            """
            resp = generate_with_retry(
                client=client,
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=LaymanQueryPlan,
                    temperature=0.1
                )
            )
            q_plan = LaymanQueryPlan.model_validate_json(resp.text)
            if effective_level == "All Levels (General)" and q_plan.inferred_level in (
                "Undergraduate", "Postgraduate", "Researcher/PhD"
            ):
                effective_level = q_plan.inferred_level

            result_title = q_plan.interpreted_topic
            search_items = [(q_plan.interpreted_topic, q_plan.openalex_search_query)]
            summary_note = q_plan.plain_english_summary
            if q_plan.matched_module_note:
                summary_note += f"\n\n**Syllabus / Curriculum Match:** {q_plan.matched_module_note}"

            if q_plan.from_publication_date:
                active_from_date = q_plan.from_publication_date
            if q_plan.to_publication_date:
                active_to_date = q_plan.to_publication_date

            if q_plan.publisher_names:
                resolved_pub_ids, resolved_pub_names, unmatched_pubs = resolve_publisher_ids(q_plan.publisher_names, mailto)
                if unmatched_pubs:
                    st.warning(f"Could not match publisher(s) {', '.join(unmatched_pubs)} in OpenAlex's publisher registry.")
    else:
        result_title = selected_course
        mods = courses_dict.get(selected_course, [])
        search_items = [(m["label"], m["query"]) for m in mods]

    lvl_profile = LEVEL_CONFIGS[effective_level]
    display_from = active_from_date or (
        (today_dt - datetime.timedelta(days=lvl_profile["default_lookback_days"])).isoformat()
        if (lvl_profile["default_lookback_days"] > 0 and not bypass_level) else ""
    )

    filter_badges = [f"🔎 **Mode:** `{search_mode}`"]
    if not bypass_level:
        filter_badges.append(f"🎓 **Level:** `{effective_level}`")
        filter_badges.append(f"🧭 **Pedagogical Profile:** `{lvl_profile['badge_desc']}`")
    if display_from or active_to_date:
        filter_badges.append(f"📅 **Date Window:** `{display_from or 'Any'}` to `{active_to_date or today_str}`")
    if resolved_pub_names:
        pub_pairs = [f"{n} ({i})" for n, i in zip(resolved_pub_names, resolved_pub_ids)]
        filter_badges.append(f"🏢 **Publisher Filter:** `{' OR '.join(pub_pairs)}`")

    banner_text = f"**Search Target:** {result_title}\n\n{summary_note}" if summary_note else f"Loaded Course: **{result_title}** ({len(search_items)} modules)"
    banner_text += "\n\n**Active Verification Filters:** " + "  |  ".join(filter_badges)
    st.success(banner_text)

    all_data = {"subscribed": {}, "open_access": {}, "whole_openalex": {}}
    if search_items:
        progress = st.progress(0, text="Searching Subscribed Holdings, Open Access, and Whole OpenAlex...")
        total_steps = max(len(search_items) * 3, 1)
        step_count = 0

        pub_display_joined = " | ".join(resolved_pub_names)
        for mod_label, query_str in search_items:
            for tier_key in ["subscribed", "open_access", "whole_openalex"]:
                arts, chaps, chap_stats = fetch_articles_and_chapters(
                    search_query=query_str,
                    student_level=effective_level,
                    tier=tier_key,
                    source_ids=source_ids,
                    issns=issns,
                    isbns=isbns,
                    mailto=mailto,
                    from_date=active_from_date,
                    to_date=active_to_date,
                    publisher_ids=resolved_pub_ids,
                    publisher_names=resolved_pub_names,
                    extra_openalex_filters=extra_biblio_filters,
                    bypass_level_restrictions=bypass_level
                )
                if not has_question and has_course:
                    mod_meta = next((m for m in courses_dict.get(selected_course, []) if m["label"] == mod_label), None)
                    sec_label = f"{mod_label} — {', '.join(mod_meta['concepts'][:3])}" if mod_meta else mod_label
                    for item in arts + chaps:
                        item["syllabus_section"] = sec_label

                all_data[tier_key][mod_label] = {
                    "query": query_str or raw_input,
                    "level_profile": "Direct Bibliographic Lookup" if bypass_level else f"{effective_level} ({lvl_profile['badge_desc']})",
                    "from_date": display_from,
                    "to_date": active_to_date,
                    "publisher": pub_display_joined,
                    "articles": arts,
                    "chapters": chaps,
                    "chap_exact_count": chap_stats.get("exact", 0),
                    "chap_fallback_count": chap_stats.get("fallback", 0)
                }
                step_count += 1
                progress.progress(step_count / total_steps, text=f"Processed {mod_label} ({tier_key})...")

        if has_question and courses_dict and api_key:
            progress.progress(0.95, text="Mapping each result to its exact syllabus / curriculum section...")
            client = genai.Client(api_key=api_key)
            all_retrieved_items = []
            for tier_key in ["subscribed", "open_access", "whole_openalex"]:
                for payload in all_data[tier_key].values():
                    all_retrieved_items.extend(payload["articles"])
                    all_retrieved_items.extend(payload["chapters"])
            annotate_results_with_syllabus_sections(client, all_retrieved_items, courses_dict, selected_course)

        progress.empty()

    if st.session_state.get("last_openalex_error"):
        st.warning(st.session_state.pop("last_openalex_error"))
    st.session_state["portal_results"] = all_data
    st.session_state["result_title"] = result_title
    st.session_state["has_subs"] = bool(source_ids or issns or isbns)
    st.session_state["source_card_payload"] = source_card_payload

if "portal_results" in st.session_state:
    results = st.session_state["portal_results"]
    result_title = st.session_state["result_title"]
    has_subs = st.session_state["has_subs"]
    source_card = st.session_state.get("source_card_payload")

    if source_card:
        sc_title = source_card["title"]
        sc_meta = source_card.get("meta") or {}
        sc_sub = source_card.get("sub_check") or {}
        is_sub = sc_sub.get("is_subscribed", False)
        direct_url = sc_sub.get("direct_link") or ""
        pub_label = sc_meta.get("publisher", "Institutional Holding")
        issn_label = sc_meta.get("issn_l") or (sc_sub.get("matched_record") or {}).get("identifier") or "N/A"
        src_type_label = (sc_meta.get("type") or "Journal / eBook").title()
        works_cnt = sc_meta.get("works_count", 0)

        if is_sub:
            btn_html = (
                f"<a href='{direct_url}' target='_blank' style='display:inline-block;background:#166534;color:#ffffff;"
                f"font-weight:700;font-size:14px;padding:10px 18px;border-radius:6px;text-decoration:none;margin-top:8px;'>"
                f"🏛️ Open Subscribed {src_type_label} Directly &rarr;</a>"
                if direct_url else "<span style='color:#166534;font-weight:700;'>✅ Included in Institutional Subscription</span>"
            )
            st.markdown(
                f"""
                <div style="background:#f0fdf4;border:2px solid #22c55e;border-radius:10px;padding:16px 20px;margin:10px 0 16px 0;">
                  <div style="font-size:12px;font-weight:700;color:#166534;text-transform:uppercase;letter-spacing:0.6px;">
                    ✅ Subscribed by {catalog.get('institute_name', 'Institutional Library')} &bull; Direct Single-Link Access
                  </div>
                  <div style="font-size:19px;font-weight:700;color:#0f172a;margin:4px 0;">{sc_title}</div>
                  <div style="font-size:13px;color:#334155;">
                    <strong>Publisher:</strong> {pub_label} &nbsp;|&nbsp; <strong>Type:</strong> {src_type_label} &nbsp;|&nbsp;
                    <strong>ISSN / ID:</strong> {issn_label} &nbsp;|&nbsp; <strong>Indexed Works:</strong> {works_cnt:,}
                  </div>
                  {btn_html}
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            oa_badge = "🔓 Open Access Venue" if sc_meta.get("is_oa") else "ℹ️ Not in Subscribed Holdings"
            btn_html = (
                f"<a href='{direct_url}' target='_blank' style='display:inline-block;background:#1e40af;color:#ffffff;"
                f"font-weight:700;font-size:13px;padding:8px 16px;border-radius:6px;text-decoration:none;margin-top:8px;'>"
                f"🌐 Visit Publisher / OpenAlex Source Page &rarr;</a>"
                if direct_url else ""
            )
            st.markdown(
                f"""
                <div style="background:#f8fafc;border:1.5px solid #cbd5e1;border-radius:10px;padding:16px 20px;margin:10px 0 16px 0;">
                  <div style="font-size:12px;font-weight:700;color:#475569;text-transform:uppercase;letter-spacing:0.6px;">
                    {oa_badge}
                  </div>
                  <div style="font-size:19px;font-weight:700;color:#0f172a;margin:4px 0;">{sc_title}</div>
                  <div style="font-size:13px;color:#334155;">
                    <strong>Publisher:</strong> {pub_label} &nbsp;|&nbsp; <strong>Type:</strong> {src_type_label} &nbsp;|&nbsp;
                    <strong>ISSN / ID:</strong> {issn_label} &nbsp;|&nbsp; <strong>Indexed Works:</strong> {works_cnt:,}
                  </div>
                  {btn_html}
                </div>
                """,
                unsafe_allow_html=True
            )

    EXPORT_COLS = [
        "title", "syllabus_section", "publisher_match", "publication_date", "year", "publisher", "venue",
        "issn_l", "type", "authors", "citations", "is_oa", "doi", "url", "openalex_id"
    ]

    master_rows = []
    tier_labels = [
        ("subscribed", "1. Subscribed Holding"),
        ("open_access", "2. Open Access"),
        ("whole_openalex", "3. Global OpenAlex")
    ]
    all_modules_order = list(results["whole_openalex"].keys())
    for mod_name in all_modules_order:
        for tier_key, tier_display in tier_labels:
            payload = results[tier_key].get(mod_name, {})
            for rank, item in enumerate(payload.get("articles", []), 1):
                clean_row = {k: item.get(k, "") for k in EXPORT_COLS}
                master_rows.append({
                    "Curriculum_Section": mod_name,
                    "Academic_Level_Profile": payload.get("level_profile", ""),
                    "Access_Source": tier_display,
                    "Content_Type": "Article",
                    "Rank": rank,
                    **clean_row
                })
            for rank, item in enumerate(payload.get("chapters", []), 1):
                clean_row = {k: item.get(k, "") for k in EXPORT_COLS}
                master_rows.append({
                    "Curriculum_Section": mod_name,
                    "Academic_Level_Profile": payload.get("level_profile", ""),
                    "Access_Source": tier_display,
                    "Content_Type": "Book Chapter / eBook",
                    "Rank": rank,
                    **clean_row
                })

    df_master = pd.DataFrame(master_rows)

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df_master.to_excel(writer, sheet_name="0_Single_Master_Report", index=False)
        for tier_key, sheet_prefix in [
            ("subscribed", "1_Subscribed"),
            ("open_access", "2_OpenAccess"),
            ("whole_openalex", "3_WholeOpenAlex")
        ]:
            rows = []
            for mod_name, payload in results[tier_key].items():
                for rank, item in enumerate(payload["articles"], 1):
                    clean_row = {k: item.get(k, "") for k in EXPORT_COLS}
                    rows.append({
                        "Topic / Module": mod_name,
                        "Academic_Level_Profile": payload.get("level_profile", ""),
                        "Category": "Article",
                        "Rank": rank,
                        "Applied_From_Date": payload.get("from_date", ""),
                        "Applied_Publisher_Filter": payload.get("publisher", ""),
                        **clean_row
                    })
                for rank, item in enumerate(payload["chapters"], 1):
                    clean_row = {k: item.get(k, "") for k in EXPORT_COLS}
                    rows.append({
                        "Topic / Module": mod_name,
                        "Academic_Level_Profile": payload.get("level_profile", ""),
                        "Category": "Book Chapter",
                        "Rank": rank,
                        "Applied_From_Date": payload.get("from_date", ""),
                        "Applied_Publisher_Filter": payload.get("publisher", ""),
                        **clean_row
                    })
            pd.DataFrame(rows).to_excel(writer, sheet_name=sheet_prefix, index=False)

    st.download_button(
        label="📥 Download Complete Verification & Curriculum Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', result_title)}_Curriculum_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary"
    )

    tab_sub, tab_oa, tab_all, tab_infographic = st.tabs([
        f"🏛️ 1. Subscribed Content ({SUBSCRIBED_TIER_LIMIT} + {SUBSCRIBED_TIER_LIMIT})",
        f"🔓 2. Open Access Only ({GENERAL_TIER_LIMIT} + {GENERAL_TIER_LIMIT})",
        f"🌐 3. Whole OpenAlex ({GENERAL_TIER_LIMIT} + {GENERAL_TIER_LIMIT})",
        "🎨 4. Marketing Infographic Flyer (Clickable PDF & Email)"
    ])

    DISPLAY_COLS = [
        "title", "syllabus_section", "publisher_match", "publication_date", "year", "publisher", "venue",
        "issn_l", "type", "authors", "citations", "is_oa", "doi", "url"
    ]

    def render_tier_tab(tab_container, tier_key: str, tier_cap: int):
        with tab_container:
            if tier_key == "subscribed" and not has_subs:
                st.warning(
                    "No Subscribed Holdings have been uploaded by the Librarian yet. "
                    "Explore **Tab 2 (Open Access Only)** and **Tab 3 (Whole OpenAlex)** below, "
                    "or unlock **Librarian / Admin Setup** in the sidebar to upload subscribed ISSN/ISBN files."
                )
                return

            modules = list(results[tier_key].keys())
            if not modules:
                st.info("Direct source link displayed above.")
                return
            selected_mod = st.selectbox("Select Topic / Syllabus Module", options=modules, key=f"select_{tier_key}")
            mod_data = results[tier_key][selected_mod]

            meta_line = f"Search Target: `{mod_data['query']}`  |  Level Profile: `{mod_data.get('level_profile', '')}`"
            if mod_data.get("from_date"):
                meta_line += f"  |  From Date: `{mod_data['from_date']}`"
            if mod_data.get("publisher"):
                meta_line += f"  |  Publisher: `{mod_data['publisher']}`"
            st.caption(meta_line)

            sub_art_tab, sub_chap_tab = st.tabs([
                f"📄 Top {tier_cap} Articles ({len(mod_data['articles'])} found)",
                f"📚 Top {tier_cap} Book Chapters ({len(mod_data['chapters'])} found)"
            ])

            with sub_art_tab:
                if mod_data["articles"]:
                    df_a = pd.DataFrame(mod_data["articles"])[DISPLAY_COLS]
                    df_a.index = range(1, len(df_a) + 1)
                    st.dataframe(
                        df_a,
                        column_config={
                            "syllabus_section": st.column_config.TextColumn("Syllabus / Curriculum Section", width="medium"),
                            "publisher_match": st.column_config.TextColumn("Publisher Match Status", width="medium"),
                            "url": st.column_config.LinkColumn("Read / Link"),
                            "doi": st.column_config.LinkColumn("DOI")
                        },
                        use_container_width=True
                    )
                else:
                    st.info("No articles matched this query under the current filter.")

            with sub_chap_tab:
                if mod_data.get("publisher") and mod_data.get("chap_fallback_count", 0) > 0:
                    st.info(
                        f"ℹ️ **OpenAlex Chapter Indexing Note:** OpenAlex indexed **{mod_data.get('chap_exact_count', 0)}** "
                        f"book chapter(s) directly tagged under **{mod_data['publisher']}** for this query/timeframe. "
                        f"To provide a complete reading list, the remaining **{mod_data['chap_fallback_count']}** slot(s) "
                        f"were filled with top-ranked chapters from other publishers (labeled in the **Publisher Match Status** column)."
                    )
                if mod_data["chapters"]:
                    df_c = pd.DataFrame(mod_data["chapters"])[DISPLAY_COLS]
                    df_c.index = range(1, len(df_c) + 1)
                    st.dataframe(
                        df_c,
                        column_config={
                            "syllabus_section": st.column_config.TextColumn("Syllabus / Curriculum Section", width="medium"),
                            "publisher_match": st.column_config.TextColumn("Publisher Match Status", width="medium"),
                            "url": st.column_config.LinkColumn("Read / Link"),
                            "doi": st.column_config.LinkColumn("DOI")
                        },
                        use_container_width=True
                    )
                else:
                    st.info("No book chapters matched this query under the current filter.")

    render_tier_tab(tab_sub, "subscribed", SUBSCRIBED_TIER_LIMIT)
    render_tier_tab(tab_oa, "open_access", GENERAL_TIER_LIMIT)
    render_tier_tab(tab_all, "whole_openalex", GENERAL_TIER_LIMIT)

    with tab_infographic:
        st.subheader("🎨 Generate Clickable Marketing & Librarian Infographic Bulletin")
        st.markdown(
            "Customize which content pools (**Subscribed**, **Open Access**, and/or **Whole OpenAlex**), "
            "**Articles vs. Book Chapters**, and **how many items per section** appear in your clickable PDF and HTML email bulletin."
        )
        inf_c1, inf_c2, inf_c3 = st.columns([1.3, 1.0, 1.2])
        with inf_c1:
            inf_inst = st.text_input("Target Institute / Library Name", value=catalog.get("institute_name", "Institutional Library"), key="inf_inst")
        with inf_c2:
            inf_period = st.selectbox("Bulletin Frequency Label", ["Weekly Research & Curriculum Digest", "Monthly Library Usage Bulletin", "Special Faculty & Student Alert"], key="inf_period")
        with inf_c3:
            inf_portal_link = st.text_input("Live Portal URL (for CTA button)", value=default_portal_url, placeholder="https://your-portal.streamlit.app", key="inf_url")

        inf_opt1, inf_opt2, inf_opt3 = st.columns([1.4, 1.1, 0.9])
        with inf_opt1:
            selected_pools = st.multiselect(
                "Content Pools to Include",
                options=["Subscribed Holdings", "Open Access", "Whole OpenAlex (Global Catalog)"],
                default=["Subscribed Holdings", "Open Access", "Whole OpenAlex (Global Catalog)"],
                key="inf_pools"
            )
        with inf_opt2:
            selected_formats = st.multiselect(
                "Document Types to Feature",
                options=["Research Articles", "Book Chapters"],
                default=["Research Articles", "Book Chapters"],
                key="inf_formats"
            )
        with inf_opt3:
            items_per_sec = st.slider("Items per Section", min_value=2, max_value=15, value=5, key="inf_count")

        inf_title = st.text_input("Infographic Headline", value=f"Curated Reading Bulletin: {result_title}", key="inf_title")
        inf_note = st.text_input("Librarian / Marketing Note (Optional)", value="Click any title or 'OPEN PAPER ->' button below to access full-text articles and book chapters.", key="inf_note")

        def collect_pool_items(tier_key: str, want_articles: bool, want_chapters: bool, limit: int) -> List[dict]:
            seen_ids = set()
            art_list, chap_list = [], []
            for payload in results[tier_key].values():
                if want_articles:
                    for it in payload["articles"]:
                        if it["openalex_id"] not in seen_ids:
                            seen_ids.add(it["openalex_id"])
                            art_list.append(it)
                if want_chapters:
                    for it in payload["chapters"]:
                        if it["openalex_id"] not in seen_ids:
                            seen_ids.add(it["openalex_id"])
                            chap_list.append(it)
            if want_articles and want_chapters:
                half = max(limit // 2, 1)
                combined = art_list[:limit - half] + chap_list[:half]
                if len(combined) < limit:
                    for extra in (art_list + chap_list):
                        if extra not in combined:
                            combined.append(extra)
                            if len(combined) >= limit:
                                break
                return combined[:limit]
            return (art_list if want_articles else chap_list)[:limit]

        want_art = "Research Articles" in selected_formats
        want_chap = "Book Chapters" in selected_formats

        pdf_sections = []
        html_sections = []

        if "Subscribed Holdings" in selected_pools:
            sub_items = collect_pool_items("subscribed", want_art, want_chap, items_per_sec)
            pdf_sections.append(("INSTITUTIONAL SUBSCRIBED HIGHLIGHTS", (20, 52, 92), sub_items))
            html_sections.append(("🏛️ Institutional Subscribed Highlights", "#14345c", sub_items))

        if "Open Access" in selected_pools:
            oa_items = collect_pool_items("open_access", want_art, want_chap, items_per_sec)
            pdf_sections.append(("OPEN ACCESS & FREE FULL-TEXT HIGHLIGHTS", (22, 101, 52), oa_items))
            html_sections.append(("🔓 Open Access & Free Full-Text Highlights", "#166534", oa_items))

        if "Whole OpenAlex (Global Catalog)" in selected_pools:
            global_items = collect_pool_items("whole_openalex", want_art, want_chap, items_per_sec)
            pdf_sections.append(("GLOBAL OPENALEX ARTICLES & BOOK CHAPTERS", (124, 45, 18), global_items))
            html_sections.append(("🌐 Global OpenAlex Articles & Book Chapters", "#7c2d12", global_items))

        pdf_bytes = build_clickable_infographic_pdf(
            institute_name=inf_inst,
            bulletin_title=inf_title,
            period_label=inf_period,
            portal_url=inf_portal_link,
            sections=pdf_sections,
            custom_note=inf_note
        )
        html_bulletin = build_clickable_html_bulletin(
            institute_name=inf_inst,
            bulletin_title=inf_title,
            period_label=inf_period,
            portal_url=inf_portal_link,
            sections=html_sections,
            custom_note=inf_note
        )

        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            st.download_button(
                label="📄 Download Clickable Infographic Flyer (.pdf)",
                data=pdf_bytes,
                file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', inf_inst)}_Infographic_Bulletin.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
        with dl_c2:
            st.download_button(
                label="📧 Download Ready-to-Send Email Flyer (.html)",
                data=html_bulletin,
                file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', inf_inst)}_Email_Bulletin.html",
                mime="text/html",
                use_container_width=True
            )

        st.markdown("**Live Visual Preview (All Links Clickable):**")
        st.components.v1.html(html_bulletin, height=680, scrolling=True)
