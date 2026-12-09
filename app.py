import os
import io
import re
import json
import time
import datetime
import requests
import pandas as pd
import streamlit as st
from typing import List, Literal, Tuple, Optional, Dict, Set
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from pypdf import PdfReader
from docx import Document

st.set_page_config(
    page_title="Academic Curriculum & Discovery Portal",
    page_icon="🎓",
    layout="wide"
)

MODEL_ID = "gemini-3.5-flash-lite"
CATALOG_FILE = "institute_catalog.json"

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
    for i in range(0, len(issn_list), 50):
        batch = issn_list[i:i+50]
        url = "https://api.openalex.org/sources"
        params = {
            "filter": f"issn:{'|'.join(batch)}",
            "per-page": 200,
            "mailto": mailto
        }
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
    for pub_name in publisher_names:
        if not pub_name or not pub_name.strip():
            continue
        try:
            resp = requests.get(
                "https://api.openalex.org/publishers",
                params={"search": pub_name.strip(), "per-page": 5, "mailto": mailto},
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

def _query_openalex(search_query: str, filters: List[str], per_page: int, mailto: str, page: int = 1) -> List[dict]:
    base_url = "https://api.openalex.org/works"
    params = {
        "search": search_query,
        "filter": ",".join(filters),
        "sort": "relevance_score:desc",
        "per-page": per_page,
        "page": page,
        "mailto": mailto
    }
    for attempt in range(3):
        resp = requests.get(base_url, params=params, timeout=25)
        if resp.status_code == 200:
            cleaned = []
            for w in resp.json().get("results", []):
                primary_loc = w.get("primary_location") or {}
                source = primary_loc.get("source") or {}
                oa_info = w.get("open_access") or {}
                biblio = w.get("biblio") or {}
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
                raw_isbn = re.sub(r"[^0-9X]", "", str(biblio.get("isbn") or "").upper())

                cleaned.append({
                    "openalex_id": w.get("id", ""),
                    "_source_id": src_short_id,
                    "_all_issns": all_src_issns,
                    "_isbn": raw_isbn,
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
            time.sleep(2 ** attempt)
        else:
            break
    return []

def _matches_subscribed_catalog(
    item: dict,
    source_id_set: Set[str],
    issn_set: Set[str],
    isbn_set: Set[str]
) -> bool:
    if item.get("_source_id") and item["_source_id"] in source_id_set:
        return True
    for issn_val in item.get("_all_issns", []):
        if issn_val in issn_set:
            return True
    if item.get("_isbn") and item["_isbn"] in isbn_set:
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
    page: int = 1
) -> Tuple[List[dict], int, int]:
    """
    Returns (chapters_list, exact_publisher_count, fallback_other_publisher_count).
    """
    if not pub_filters or not publisher_names:
        items = _query_openalex(search_query, base_chap_filters, per_page, mailto, page=page)
        for it in items:
            it["publisher_match"] = "All Publishers"
        return items[:per_page], len(items[:per_page]), 0

    # Stage 1A: Primary lookup via OpenAlex host_organization_lineage
    results = _query_openalex(search_query, base_chap_filters + pub_filters, per_page, mailto, page=page)
    for it in results:
        it["publisher_match"] = "Verified Requested Publisher"
    seen = {r["openalex_id"] for r in results}

    # Stage 1B: Check raw_source_name for book imprints belonging to requested publishers
    for pub_name in publisher_names:
        if len(results) >= per_page:
            break
        raw_src_items = _query_openalex(
            search_query,
            base_chap_filters + [f"primary_location.raw_source_name.search:{pub_name}"],
            per_page,
            mailto,
            page=page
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

    # Stage 2: If OpenAlex has fewer than per_page indexed chapters for the requested publishers,
    # backfill remaining slots from other publishers and flag each row clearly.
    if len(results) < per_page:
        broad_items = _query_openalex(search_query, base_chap_filters, per_page, mailto, page=page)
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
    date_filters = []
    if from_date and re.match(r"^\d{4}-\d{2}-\d{2}$", from_date):
        date_filters.append(f"from_publication_date:{from_date}")
    if to_date and re.match(r"^\d{4}-\d{2}-\d{2}$", to_date):
        date_filters.append(f"to_publication_date:{to_date}")

    pub_filters = []
    if publisher_ids:
        pub_filters.append(f"primary_location.source.host_organization_lineage:{'|'.join(publisher_ids)}")

    all_extra_filters = date_filters + pub_filters
    pub_names_list = publisher_names or []
    chap_stats = {"exact": 0, "fallback": 0}

    if tier == "subscribed":
        if not source_ids and not issns and not isbns:
            return [], [], chap_stats
        all_art_types = "type:article|review|preprint"
        all_chap_types = "type:book-chapter|book"
        articles, chapters = [], []
        seen_a, seen_c = set(), set()

        if 0 < len(source_ids) <= 50:
            sub_filter = f"primary_location.source.id:{'|'.join(source_ids)}"
            for item in _query_openalex(search_query, [all_art_types, sub_filter] + all_extra_filters, 25, mailto):
                if item["openalex_id"] not in seen_a:
                    item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
                    seen_a.add(item["openalex_id"])
                    articles.append(item)
            ch_batch, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
                search_query, [all_chap_types, sub_filter] + date_filters, pub_filters, pub_names_list, 25, mailto
            )
            for item in ch_batch:
                if item["openalex_id"] not in seen_c:
                    seen_c.add(item["openalex_id"])
                    chapters.append(item)

        if 0 < len(isbns) <= 50 and len(chapters) < 25:
            isbn_filter = f"biblio.isbn:{'|'.join(isbns)}"
            ch_batch, _, _ = _fetch_chapters_with_transparent_fallback(
                search_query, [all_chap_types, isbn_filter] + date_filters, pub_filters, pub_names_list, 25 - len(chapters), mailto
            )
            for item in ch_batch:
                if item["openalex_id"] not in seen_c:
                    seen_c.add(item["openalex_id"])
                    chapters.append(item)

        if len(source_ids) > 50 or len(issns) > 50 or len(isbns) > 50 or (not source_ids and issns):
            source_id_set = set(source_ids)
            issn_set = {x.upper() for x in issns}
            isbn_set = {re.sub(r"[^0-9X]", "", x.upper()) for x in isbns}

            for pg in (1, 2):
                if len(articles) >= 25:
                    break
                pool_a = _query_openalex(search_query, [all_art_types] + all_extra_filters, 200, mailto, page=pg)
                if not pool_a:
                    break
                for item in pool_a:
                    if item["openalex_id"] not in seen_a and _matches_subscribed_catalog(item, source_id_set, issn_set, isbn_set):
                        item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
                        seen_a.add(item["openalex_id"])
                        articles.append(item)
                        if len(articles) >= 25:
                            break

            for pg in (1, 2):
                if len(chapters) >= 25:
                    break
                pool_c, _, _ = _fetch_chapters_with_transparent_fallback(
                    search_query, [all_chap_types] + date_filters, pub_filters, pub_names_list, 200, mailto, page=pg
                )
                if not pool_c:
                    break
                for item in pool_c:
                    if item["openalex_id"] not in seen_c and _matches_subscribed_catalog(item, source_id_set, issn_set, isbn_set):
                        seen_c.add(item["openalex_id"])
                        chapters.append(item)
                        if len(chapters) >= 25:
                            break

        chapters = chapters[:25]
        chap_stats["exact"] = sum(1 for c in chapters if c.get("publisher_match") == "Verified Requested Publisher")
        chap_stats["fallback"] = sum(1 for c in chapters if str(c.get("publisher_match", "")).startswith("Fallback:"))
        return articles[:25], chapters, chap_stats

    if student_level == "Undergraduate":
        article_types = "type:review|article"
        chapter_types = "type:book-chapter|book"
    elif student_level == "Postgraduate":
        article_types = "type:article|review"
        chapter_types = "type:book-chapter|book"
    elif student_level == "Researcher/PhD":
        article_types = "type:article|preprint"
        chapter_types = "type:book-chapter"
    else:
        article_types = "type:article|review|preprint"
        chapter_types = "type:book-chapter|book"

    if tier == "open_access":
        doaj_art = _query_openalex(
            search_query, [article_types, "is_oa:true", "primary_location.source.is_in_doaj:true"] + all_extra_filters, 25, mailto
        )
        core_art = _query_openalex(
            search_query, [article_types, "is_oa:true", "primary_location.source.is_core:true"] + all_extra_filters, 25, mailto
        )
        seen_a, articles = set(), []
        for item in doaj_art + core_art:
            if item["openalex_id"] not in seen_a:
                item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
                seen_a.add(item["openalex_id"])
                articles.append(item)
        chapters, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
            search_query, [chapter_types, "is_oa:true"] + date_filters, pub_filters, pub_names_list, 25, mailto
        )
        chap_stats = {"exact": ex_c, "fallback": fb_c}
        return articles[:25], chapters[:25], chap_stats

    articles = _query_openalex(search_query, [article_types] + all_extra_filters, 25, mailto)
    for item in articles:
        item["publisher_match"] = "Verified Requested Publisher" if pub_filters else "All Publishers"
    chapters, ex_c, fb_c = _fetch_chapters_with_transparent_fallback(
        search_query, [chapter_types] + date_filters, pub_filters, pub_names_list, 25, mailto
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

catalog = load_catalog()
secret_api_key = get_secret("GEMINI_API_KEY", "")
admin_passcode = get_secret("ADMIN_PASSWORD", "admin123")
mailto = get_secret("OPENALEX_EMAIL", "library@university.edu")

with st.sidebar:
    st.header("🏛️ Institutional Status")
    st.markdown(f"**Institute:** {catalog.get('institute_name', 'Institutional Library')}")
    journal_display_count = max(len(catalog.get("source_ids", [])), len(catalog.get("issns", [])))
    st.caption(
        f"• **Subscribed Journals:** {journal_display_count:,}\n"
        f"• **Subscribed ISBNs:** {len(catalog.get('isbns', [])):,}\n"
        f"• **Loaded Courses:** {len(catalog.get('courses', {}))}"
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
                    new_sids, new_issns, new_isbns, sheet_cnt = parse_multiple_subscription_files(sub_files, mailto)
                    catalog["source_ids"] = sorted(list(set(catalog.get("source_ids", []) + new_sids)))
                    catalog["issns"] = sorted(list(set(catalog.get("issns", []) + new_issns)))
                    catalog["isbns"] = sorted(list(set(catalog.get("isbns", []) + new_isbns)))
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

            st.subheader("3. Backup / Restore Institute Profile")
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
                    "courses": {}
                })
                st.rerun()
        elif entered_pass:
            st.error("Incorrect passcode.")

st.title("🎓 Academic Curriculum & Discovery Portal")
st.markdown(
    "Ask any question in plain everyday language—including **date windows** (e.g., *'from last 2 years'*) or **one or multiple publishers** "
    "(e.g., *'only from Elsevier and Springer'*)—to get results from **Subscribed Holdings**, **Open Access**, and **Global OpenAlex**, "
    "automatically mapped to the exact **Syllabus / Curriculum Section**."
)

col_lvl, col_crs, col_time = st.columns([1.1, 1.3, 1.0])
with col_lvl:
    student_level = st.selectbox(
        "Academic Level (Optional)",
        options=["All Levels (General)", "Undergraduate", "Postgraduate", "Researcher/PhD"],
        index=0
    )

course_options = ["All Courses / General Search"] + sorted(list(catalog.get("courses", {}).keys()))
with col_crs:
    selected_course = st.selectbox(
        "Course / Syllabus (Optional)",
        options=course_options,
        index=0
    )

with col_time:
    timeframe_choice = st.selectbox(
        "Publication Timeframe (Optional)",
        options=["Any Year (or Query-Based)", "Last 1 Year", "Last 2 Years", "Last 5 Years"],
        index=0
    )

layman_question = st.text_area(
    "Ask your question or enter a topic in simple everyday language (leave blank to load full selected course modules):",
    placeholder="e.g., I am a BTech 1st year student, give me content for lithium batteries from last 2 years from Elsevier and Springer only...",
    height=95
)

level_prompt_guide = {
    "All Levels (General)": "Provide a balanced academic query covering core principles and authoritative scholarly literature.",
    "Undergraduate": "Target foundational concepts, introductory textbook topics, and broad overview terms.",
    "Postgraduate": "Target advanced theoretical frameworks, applied methodologies, and specialized subject terms.",
    "Researcher/PhD": "Target granular empirical methods, state-of-the-art techniques, and specialized research terminology."
}[student_level]

if st.button("🚀 Discover Articles & Book Chapters", type="primary", use_container_width=True):
    has_question = bool(layman_question and layman_question.strip())
    has_course = selected_course != "All Courses / General Search"

    if not has_question and not has_course:
        st.error("Please type a question/topic above, or select a specific Course from the dropdown.")
        st.stop()

    if has_question and not api_key:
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
    effective_level = student_level

    if has_question:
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
            "{layman_question.strip()}"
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

    filter_badges = [f"🎓 **Level:** `{effective_level}`"]
    if active_from_date or active_to_date:
        filter_badges.append(f"📅 **Date Window:** `{active_from_date or 'Any'}` to `{active_to_date or today_str}`")
    if resolved_pub_names:
        pub_pairs = [f"{n} ({i})" for n, i in zip(resolved_pub_names, resolved_pub_ids)]
        filter_badges.append(f"🏢 **Publisher Filter:** `{' OR '.join(pub_pairs)}`")

    banner_text = f"**Topic Identified:** {result_title}\n\n{summary_note}" if summary_note else f"Loaded Course: **{result_title}** ({len(search_items)} modules)"
    banner_text += "\n\n**Active Verification Filters:** " + "  |  ".join(filter_badges)
    st.success(banner_text)

    all_data = {"subscribed": {}, "open_access": {}, "whole_openalex": {}}
    progress = st.progress(0, text="Searching Subscribed Holdings, Open Access, and Whole OpenAlex...")
    total_steps = max(len(search_items) * 3, 1)
    step_count = 0

    pub_display_joined = " | ".join(resolved_pub_names)
    for mod_label, query_str in search_items:
        for tier_key in ["subscribed", "open_access", "whole_openalex"]:
            arts, chaps, chap_stats = fetch_25_articles_and_25_chapters(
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
                publisher_names=resolved_pub_names
            )
            if not has_question and has_course:
                mod_meta = next((m for m in courses_dict.get(selected_course, []) if m["label"] == mod_label), None)
                sec_label = f"{mod_label} — {', '.join(mod_meta['concepts'][:3])}" if mod_meta else mod_label
                for item in arts + chaps:
                    item["syllabus_section"] = sec_label

            all_data[tier_key][mod_label] = {
                "query": query_str,
                "from_date": active_from_date,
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
    st.session_state["portal_results"] = all_data
    st.session_state["result_title"] = result_title
    st.session_state["has_subs"] = bool(source_ids or issns or isbns)

if "portal_results" in st.session_state:
    results = st.session_state["portal_results"]
    result_title = st.session_state["result_title"]
    has_subs = st.session_state["has_subs"]

    EXPORT_COLS = [
        "title", "syllabus_section", "publisher_match", "publication_date", "year", "publisher", "venue",
        "issn_l", "type", "authors", "citations", "is_oa", "doi", "url", "openalex_id"
    ]

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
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
        file_name=f"{re.sub(r'[^A-Za-z0-9]+', '_', result_title)}_Discovery.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    tab_sub, tab_oa, tab_all = st.tabs([
        "🏛️ 1. Subscribed Content (25 + 25)",
        "🔓 2. Open Access Only (25 + 25)",
        "🌐 3. Whole OpenAlex (25 + 25)"
    ])

    DISPLAY_COLS = [
        "title", "syllabus_section", "publisher_match", "publication_date", "year", "publisher", "venue",
        "issn_l", "type", "authors", "citations", "is_oa", "doi", "url"
    ]

    def render_tier_tab(tab_container, tier_key: str):
        with tab_container:
            if tier_key == "subscribed" and not has_subs:
                st.warning(
                    "No Subscribed Holdings have been uploaded by the Librarian yet. "
                    "Explore **Tab 2 (Open Access Only)** and **Tab 3 (Whole OpenAlex)** below, "
                    "or unlock **Librarian / Admin Setup** in the sidebar to upload subscribed ISSN/ISBN files."
                )
                return

            modules = list(results[tier_key].keys())
            selected_mod = st.selectbox("Select Topic / Syllabus Module", options=modules, key=f"select_{tier_key}")
            mod_data = results[tier_key][selected_mod]

            meta_line = f"Academic Keywords: `{mod_data['query']}`"
            if mod_data.get("from_date"):
                meta_line += f"  |  From Date: `{mod_data['from_date']}`"
            if mod_data.get("publisher"):
                meta_line += f"  |  Publisher: `{mod_data['publisher']}`"
            st.caption(meta_line)

            sub_art_tab, sub_chap_tab = st.tabs([
                f"📄 Top 25 Articles ({len(mod_data['articles'])} found)",
                f"📚 Top 25 Book Chapters ({len(mod_data['chapters'])} found)"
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

    render_tier_tab(tab_sub, "subscribed")
    render_tier_tab(tab_oa, "open_access")
    render_tier_tab(tab_all, "whole_openalex")
