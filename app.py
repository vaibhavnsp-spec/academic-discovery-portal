import os
import io
import re
import json
import time
import datetime
import requests
import pandas as pd
import streamlit as st
from typing import List, Literal, Tuple, Optional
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
        if os.path.exists(CATALOG_FILE):
            try:
                with open(CATALOG_FILE, "r", encoding="utf-8") as f:
                    st.session_state["institute_catalog"] = json.load(f)
            except Exception:
                st.session_state["institute_catalog"] = {
                    "institute_name": "Institutional Library",
                    "source_ids": [],
                    "isbns": [],
                    "courses": {}
                }
        else:
            st.session_state["institute_catalog"] = {
                "institute_name": "Institutional Library",
                "source_ids": [],
                "isbns": [],
                "courses": {}
            }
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
    plain_english_summary: str = Field(description="2-sentence plain-language overview of what the student is exploring")
    matched_module_note: str = Field(description="Brief note linking to a relevant syllabus module if a course was selected, else empty string")
    openalex_search_query: str = Field(
        description="Clean academic topic keywords ONLY (exclude dates, years, and publisher names; 3 to 7 technical terms)"
    )
    from_publication_date: str = Field(
        default="",
        description="ISO start date YYYY-MM-DD if the user specified a recency or start date (e.g. 'last 1 year' -> 1 year ago from today; 'since 2024' -> '2024-01-01'), else empty string"
    )
    to_publication_date: str = Field(
        default="",
        description="ISO end date YYYY-MM-DD if the user specified an upper date bound (e.g. 'before 2023' -> '2022-12-31'), else empty string"
    )
    publisher_name: str = Field(
        default="",
        description="Canonical publisher name if the user explicitly requested content from a specific publisher (e.g., 'Elsevier', 'Springer Nature', 'IEEE', 'Wiley', 'AAAS', 'Oxford University Press', 'Taylor & Francis'), else empty string"
    )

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

def parse_multiple_subscription_files(uploaded_files, mailto: str) -> Tuple[List[str], List[str], int]:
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
                for val in df[col].dropna().astype(str):
                    clean_val = val.strip().upper()
                    for m in issn_pattern.findall(clean_val):
                        issns.add(m)
                    digits_only = re.sub(r"[^0-9X]", "", clean_val)
                    if len(digits_only) == 8 and ("issn" in str(col).lower() or "-" in clean_val):
                        issns.add(f"{digits_only[:4]}-{digits_only[4:]}")
                    elif len(digits_only) in (10, 13):
                        for m in isbn_pattern.findall(digits_only):
                            isbns.add(m)

    source_ids = []
    issn_list = list(issns)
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
                        source_ids.append(short_id)
        except Exception:
            pass

    return list(set(source_ids)), list(isbns), total_sheets

def resolve_publisher_id(publisher_name: str, mailto: str) -> Tuple[Optional[str], Optional[str]]:
    if not publisher_name or not publisher_name.strip():
        return None, None
    try:
        resp = requests.get(
            "https://api.openalex.org/publishers",
            params={"search": publisher_name.strip(), "per-page": 5, "mailto": mailto},
            timeout=15
        )
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            if results:
                best = sorted(results, key=lambda x: (x.get("hierarchy_level", 99), -x.get("works_count", 0)))[0]
                short_id = best.get("id", "").split("/")[-1]
                canonical = best.get("display_name", publisher_name.strip())
                return short_id, canonical
    except Exception:
        pass
    return None, None

def _query_openalex(search_query: str, filters: List[str], per_page: int, mailto: str) -> List[dict]:
    base_url = "https://api.openalex.org/works"
    params = {
        "search": search_query,
        "filter": ",".join(filters),
        "sort": "relevance_score:desc",
        "per-page": per_page,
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
                authors = [
                    a.get("author", {}).get("display_name", "")
                    for a in (w.get("authorships") or [])[:3]
                ]
                publisher_display = source.get("host_organization_name") or "Unknown Publisher"
                doi_val = w.get("doi") or ""
                cleaned.append({
                    "openalex_id": w.get("id", ""),
                    "title": w.get("display_name", "Untitled"),
                    "publication_date": w.get("publication_date", ""),
                    "year": w.get("publication_year", ""),
                    "publisher": publisher_display,
                    "venue": source.get("display_name", "Unknown Venue"),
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

def fetch_25_articles_and_25_chapters(
    search_query: str,
    student_level: str,
    tier: Literal["subscribed", "open_access", "whole_openalex"],
    source_ids: List[str],
    isbns: List[str],
    mailto: str,
    from_date: str = "",
    to_date: str = "",
    publisher_id: Optional[str] = None
) -> Tuple[List[dict], List[dict]]:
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

    extra_filters = []
    if from_date and re.match(r"^\d{4}-\d{2}-\d{2}$", from_date):
        extra_filters.append(f"from_publication_date:{from_date}")
    if to_date and re.match(r"^\d{4}-\d{2}-\d{2}$", to_date):
        extra_filters.append(f"to_publication_date:{to_date}")
    if publisher_id:
        extra_filters.append(f"primary_location.source.host_organization_lineage:{publisher_id}")

    if tier == "subscribed":
        if not source_ids and not isbns:
            return [], []
        articles, chapters = [], []
        if source_ids:
            sub_filter = f"primary_location.source.id:{'|'.join(source_ids[:50])}"
            articles = _query_openalex(search_query, [article_types, sub_filter] + extra_filters, 25, mailto)
            chapters = _query_openalex(search_query, [chapter_types, sub_filter] + extra_filters, 25, mailto)
        if isbns and len(chapters) < 25:
            isbn_filter = f"biblio.isbn:{'|'.join(isbns[:50])}"
            extra_chapters = _query_openalex(search_query, [chapter_types, isbn_filter] + extra_filters, 25 - len(chapters), mailto)
            seen = {c["openalex_id"] for c in chapters}
            for c in extra_chapters:
                if c["openalex_id"] not in seen:
                    chapters.append(c)
        return articles[:25], chapters[:25]

    if tier == "open_access":
        doaj_art = _query_openalex(
            search_query, [article_types, "is_oa:true", "primary_location.source.is_in_doaj:true"] + extra_filters, 25, mailto
        )
        core_art = _query_openalex(
            search_query, [article_types, "is_oa:true", "primary_location.source.is_core:true"] + extra_filters, 25, mailto
        )
        seen_a, articles = set(), []
        for item in doaj_art + core_art:
            if item["openalex_id"] not in seen_a:
                seen_a.add(item["openalex_id"])
                articles.append(item)
        chapters = _query_openalex(search_query, [chapter_types, "is_oa:true"] + extra_filters, 25, mailto)
        return articles[:25], chapters[:25]

    articles = _query_openalex(search_query, [article_types] + extra_filters, 25, mailto)
    chapters = _query_openalex(search_query, [chapter_types] + extra_filters, 25, mailto)
    return articles[:25], chapters[:25]

catalog = load_catalog()
secret_api_key = get_secret("GEMINI_API_KEY", "")
admin_passcode = get_secret("ADMIN_PASSWORD", "admin123")
mailto = get_secret("OPENALEX_EMAIL", "library@university.edu")

with st.sidebar:
    st.header("🏛️ Institutional Status")
    st.markdown(f"**Institute:** {catalog.get('institute_name', 'Institutional Library')}")
    st.caption(
        f"• **Subscribed Journals:** {len(catalog.get('source_ids', []))}\n"
        f"• **Subscribed ISBNs:** {len(catalog.get('isbns', []))}\n"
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
                with st.spinner("Scanning all files and sheets..."):
                    new_sids, new_isbns, sheet_cnt = parse_multiple_subscription_files(sub_files, mailto)
                    catalog["source_ids"] = sorted(list(set(catalog.get("source_ids", []) + new_sids)))
                    catalog["isbns"] = sorted(list(set(catalog.get("isbns", []) + new_isbns)))
                    save_catalog(catalog)
                st.success(f"Scanned {len(sub_files)} file(s) ({sheet_cnt} sheet(s)). Total: {len(catalog['source_ids'])} journals, {len(catalog['isbns'])} ISBNs.")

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
                    "isbns": [],
                    "courses": {}
                })
                st.rerun()
        elif entered_pass:
            st.error("Incorrect passcode.")

st.title("🎓 Academic Curriculum & Discovery Portal")
st.markdown(
    "Ask any question in plain everyday language—including **date windows** (e.g., *'from last 1 year'*) or **specific publishers** "
    "(e.g., *'from Elsevier'* or *'published by Springer'*)—or filter by **Academic Level**, **Course**, and **Timeframe**."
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
    placeholder="e.g., Give me machine learning content from Elsevier in the last 1 year OR Explain how CRISPR edits genes...",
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
    isbns = catalog.get("isbns", [])
    search_items = []
    summary_note = None
    active_from_date = ui_from_date
    active_to_date = ""
    resolved_pub_id = None
    resolved_pub_name = ""

    if has_question:
        with st.spinner("Interpreting topic, timeframe, and publisher filters with Gemini..."):
            client = genai.Client(api_key=api_key)
            course_context = ""
            if has_course:
                mods = catalog["courses"].get(selected_course, [])
                mod_summary = "; ".join(f"{m['label']} ({', '.join(m['concepts'])})" for m in mods)
                course_context = f"\nThe student is enrolled in '{selected_course}' covering: {mod_summary}.\nAnchor the academic search to this course context where relevant."

            prompt = f"""
            Today's date is {today_str}.
            A student ({student_level}) asked this query in plain everyday language:
            "{layman_question.strip()}"
            {course_context}

            {level_prompt_guide}
            Extract:
            1. openalex_search_query: ONLY the core academic subject keywords (3 to 7 technical terms). DO NOT include dates, years (like '2025' or 'last 1 year'), or publisher names inside openalex_search_query.
            2. from_publication_date & to_publication_date: If the user specifies a timeframe (e.g., "last 1 year" -> {(today_dt - datetime.timedelta(days=365)).isoformat()}, "last 6 months" -> {(today_dt - datetime.timedelta(days=182)).isoformat()}, "since 2024" -> "2024-01-01", "in 2026" -> from "2026-01-01" to "2026-12-31"), return exact YYYY-MM-DD strings. Otherwise return empty strings.
            3. publisher_name: If the user asks for content from a specific publisher (e.g., "Elsevier", "Springer", "IEEE", "Wiley", "AAAS", "Nature", "Taylor & Francis", "Oxford University Press"), return the publisher's name; otherwise return an empty string.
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
            result_title = q_plan.interpreted_topic
            search_items = [(q_plan.interpreted_topic, q_plan.openalex_search_query)]
            summary_note = q_plan.plain_english_summary
            if q_plan.matched_module_note:
                summary_note += f"\n\n**Course Connection:** {q_plan.matched_module_note}"

            if q_plan.from_publication_date:
                active_from_date = q_plan.from_publication_date
            if q_plan.to_publication_date:
                active_to_date = q_plan.to_publication_date

            if q_plan.publisher_name:
                resolved_pub_id, resolved_pub_name = resolve_publisher_id(q_plan.publisher_name, mailto)
                if not resolved_pub_id:
                    st.warning(f"Could not match publisher '{q_plan.publisher_name}' in OpenAlex's publisher registry; running search without publisher restriction.")
    else:
        result_title = selected_course
        mods = catalog["courses"].get(selected_course, [])
        search_items = [(m["label"], m["query"]) for m in mods]

    filter_badges = []
    if active_from_date or active_to_date:
        filter_badges.append(f"📅 **Date Window:** `{active_from_date or 'Any'}` to `{active_to_date or today_str}`")
    if resolved_pub_name:
        filter_badges.append(f"🏢 **Publisher Filter:** `{resolved_pub_name}` (ID: `{resolved_pub_id}`)")

    banner_text = f"**Topic Identified:** {result_title}\n\n{summary_note}" if summary_note else f"Loaded Course: **{result_title}** ({len(search_items)} modules)"
    if filter_badges:
        banner_text += "\n\n**Active Verification Filters:** " + "  |  ".join(filter_badges)
    st.success(banner_text)

    all_data = {"subscribed": {}, "open_access": {}, "whole_openalex": {}}
    progress = st.progress(0, text="Searching Subscribed Holdings, Open Access, and Whole OpenAlex...")
    total_steps = max(len(search_items) * 3, 1)
    step_count = 0

    for mod_label, query_str in search_items:
        for tier_key in ["subscribed", "open_access", "whole_openalex"]:
            arts, chaps = fetch_25_articles_and_25_chapters(
                search_query=query_str,
                student_level=student_level,
                tier=tier_key,
                source_ids=source_ids,
                isbns=isbns,
                mailto=mailto,
                from_date=active_from_date,
                to_date=active_to_date,
                publisher_id=resolved_pub_id
            )
            all_data[tier_key][mod_label] = {
                "query": query_str,
                "from_date": active_from_date,
                "to_date": active_to_date,
                "publisher": resolved_pub_name,
                "articles": arts,
                "chapters": chaps
            }
            step_count += 1
            progress.progress(step_count / total_steps, text=f"Processed {mod_label} ({tier_key})...")

    progress.empty()
    st.session_state["portal_results"] = all_data
    st.session_state["result_title"] = result_title
    st.session_state["has_subs"] = bool(source_ids or isbns)

if "portal_results" in st.session_state:
    results = st.session_state["portal_results"]
    result_title = st.session_state["result_title"]
    has_subs = st.session_state["has_subs"]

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
                    rows.append({
                        "Topic / Module": mod_name,
                        "Category": "Article",
                        "Rank": rank,
                        "Applied_From_Date": payload.get("from_date", ""),
                        "Applied_Publisher_Filter": payload.get("publisher", ""),
                        **item
                    })
                for rank, item in enumerate(payload["chapters"], 1):
                    rows.append({
                        "Topic / Module": mod_name,
                        "Category": "Book Chapter",
                        "Rank": rank,
                        "Applied_From_Date": payload.get("from_date", ""),
                        "Applied_Publisher_Filter": payload.get("publisher", ""),
                        **item
                    })
            pd.DataFrame(rows).to_excel(writer, sheet_name=sheet_prefix, index=False)

    st.download_button(
        label="📥 Download Complete Verification Report (.xlsx)",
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
        "title", "publication_date", "year", "publisher", "venue",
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
                            "url": st.column_config.LinkColumn("Read / Link"),
                            "doi": st.column_config.LinkColumn("DOI")
                        },
                        use_container_width=True
                    )
                else:
                    st.info("No articles matched this query under the current filter.")

            with sub_chap_tab:
                if mod_data["chapters"]:
                    df_c = pd.DataFrame(mod_data["chapters"])[DISPLAY_COLS]
                    df_c.index = range(1, len(df_c) + 1)
                    st.dataframe(
                        df_c,
                        column_config={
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
