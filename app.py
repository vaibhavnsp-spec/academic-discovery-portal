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
        "badge_desc": "Frontier Primary Research & Preprints (Empirical Articles & Preprints Only | Last 3 Yrs | Latest First)",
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

def parse_multiple_subscription_files(uploaded_files, mailto: str) -> Tuple[List[str], List[str], List[str], int]:
    issns = set()
    isbns = set()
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

    return sorted(list(source_ids)), issn_list, sorted(list(isbns)), total_sheets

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

def _query_openalex(
    search_query: str,
    filters: List[str],
    per_page: int,
    mailto: str,
    page: int = 1,
    sort_by: str = "relevance_score:desc"
) -> List[dict]:
    base_url = "https://api.openalex.org/works"
    params = {
        "search": search_query,
        "filter": ",".join(filters),
        "sort": sort_by,
        "per-page": per_page,
        "page": page,
        "mailto": mailto
    }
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

def fetch_25_articles_and_25_chapters(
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
    publisher_names: Optional[List[str]] = None
) -> Tuple[List[dict], List[dict], dict]:
    lvl_cfg = LEVEL_CONFIGS.get(student_level, LEVEL_CONFIGS["All Levels (General)"])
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

    all_extra_filters = date_filters + pub_filters
    pub_names_list = publisher_names or []
    chap_stats = {"exact": 0, "fallback": 0}

    if tier == "subscribed":
        if not source_ids and not issns:
            return [], [], chap_stats
        articles, chapters = [], []
        seen_a, seen_c = set(), set()

        if 0 < len(source_ids) <= 250:
            for i in range(0, len(source_ids), 50):
                if len(articles) >= 25 and len(chapters) >= 25:
                    break
                sid_batch = source_ids[i:i+50]
                sub_filter = f"primary_location.source.id:{'|'.join(sid_batch)}"
                if len(articles) < 25:
                    for item in _query_openalex(search_query, [article_types, sub_filter] + all_extra_filters, 25 - len(articles), mailto, sort_by=sort_by):
                        if item["openalex_id"] not in seen_a:
                            item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "Subscribed Holding"
                            seen_a.add(item["openalex_id"])
                            articles.append(item)
                if len(chapters) < 25:
                    for item in _query_openalex(search_query, [chapter_types, sub_filter] + all_extra_filters, 25 - len(chapters), mailto, sort_by=sort_by):
                        if item["openalex_id"] not in seen_c:
                            item["publisher_match"] = "Subscribed Series / Source"
                            seen_c.add(item["openalex_id"])
                            chapters.append(item)

        if len(source_ids) > 250 or (not source_ids and issns):
            source_id_set = set(source_ids)
            issn_set = {x.upper() for x in issns}

            for pg in (1, 2):
                if len(articles) >= 25:
                    break
                pool_a = _query_openalex(search_query, [article_types] + all_extra_filters, 200, mailto, page=pg, sort_by=sort_by)
                if not pool_a:
                    break
                for item in pool_a:
                    if item["openalex_id"] not in seen_a and _matches_subscribed_catalog(item, source_id_set, issn_set):
                        item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "Subscribed Holding"
                        seen_a.add(item["openalex_id"])
                        articles.append(item)
                        if len(articles) >= 25:
                            break

            for pg in (1, 2, 3):
                if len(chapters) >= 25:
                    break
                pool_c = _query_openalex(search_query, [chapter_types] + all_extra_filters, 200, mailto, page=pg, sort_by=sort_by)
                if not pool_c:
                    break
                for item in pool_c:
                    if item["openalex_id"] not in seen_c and _matches_subscribed_catalog(item, source_id_set, issn_set):
                        item["publisher_match"] = "Subscribed Series / Source"
                        seen_c.add(item["openalex_id"])
                        chapters.append(item)
                        if len(chapters) >= 25:
                            break

        chapters = chapters[:25]
        chap_stats["exact"] = len(chapters)
        chap_stats["fallback"] = 0
        return articles[:25], chapters, chap_stats

    if tier == "open_access":
        doaj_art = _query_openalex(
            search_query, [article_types, "is_oa:true", "primary_location.source.is_in_doaj:true"] + all_extra_filters, 25, mailto, sort_by=sort_by
        )
        core_art = _query_openalex(
            search_query, [article_types, "is_oa:true", "primary_location.source.is_core:true"] + all_extra_filters, 25, mailto, sort_by=sort_by
        )
        seen_a, articles = set(), []
        for item in doaj_art + core_art:
            if item["openalex_id"] not in seen_a:
                item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
                seen_a.add(item["openalex_id"])
                articles.append(item)
        chapters, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
            search_query, [chapter_types, "is_oa:true"] + date_filters, pub_filters, pub_names_list, 25, mailto, sort_by=sort_by
        )
        chap_stats = {"exact": ex_c, "fallback": fb_c}
        return articles[:25], chapters[:25], chap_stats

    articles = _query_openalex(search_query, [article_types] + all_extra_filters, 25, mailto, sort_by=sort_by)
    for item in articles:
        item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
    chapters, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
        search_query, [chapter_types] + date_filters, pub_filters, pub_names_list, 25, mailto, sort_by=sort_by
    )
    chap_stats = {"exact": ex_c, "fallback": fb_c}
    return articles[:25], chapters[:25], chap_stats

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
            title_to_idx[t] =
