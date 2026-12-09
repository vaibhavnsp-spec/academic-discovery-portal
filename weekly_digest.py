import os
import json
import smtplib
import datetime
import requests
from urllib.parse import quote_plus
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

CATALOG_FILE = "institute_catalog.json"
SUBSCRIBERS_FILE = "student_subscribers.json"

def fetch_top_items(query: str, filters: list, mailto: str, api_key: str = "") -> list:
    params = {
        "search": query,
        "filter": ",".join(filters),
        "sort": "relevance_score:desc",
        "per-page": 3,
        "mailto": mailto
    }
    if api_key:
        params["api_key"] = api_key
    try:
        r = requests.get("https://api.openalex.org/works", params=params, timeout=20)
        if r.status_code == 200:
            items = []
            for w in r.json().get("results", []):
                loc = w.get("primary_location") or {}
                src = loc.get("source") or {}
                oa = w.get("open_access") or {}
                items.append({
                    "id": w.get("id", ""),
                    "title": w.get("display_name", "Untitled"),
                    "publisher": src.get("host_organization_name") or loc.get("raw_source_name") or "Academic Press",
                    "venue": src.get("display_name") or loc.get("raw_source_name") or "Book / Journal",
                    "year": w.get("publication_year", ""),
                    "url": oa.get("oa_url") or loc.get("pdf_url") or w.get("doi") or ""
                })
            return items
    except Exception:
        pass
    return []

def build_email_html(inst_name: str, course_name: str, level: str, portal_url: str, sub_items: list, oa_items: list, global_items: list) -> str:
    def render_list(items, color):
        if not items:
            return "<p style='color:#64748b;font-size:13px;'>No new matches this week.</p>"
        out = []
        for idx, it in enumerate(items, 1):
            link = it["url"] or portal_url or "#"
            out.append(f"""
            <div style="background:#f8fafc;border-left:4px solid {color};padding:10px 14px;margin-bottom:9px;border-radius:5px;">
              <div style="font-size:14px;font-weight:700;color:#0f172a;">
                <a href="{link}" target="_blank" style="color:#0f172a;text-decoration:none;">{idx}. {it['title']}</a>
              </div>
              <div style="font-size:12px;color:#475569;margin:4px 0;">
                <strong>{it['publisher']}</strong> &bull; {it['venue']} ({it['year']}) &bull; <em>{it['section']}</em>
              </div>
              <a href="{link}" target="_blank" style="display:inline-block;background:{color};color:#fff;font-size:11px;font-weight:700;padding:4px 10px;border-radius:4px;text-decoration:none;">Read Full Text &rarr;</a>
            </div>
            """)
        return "\n".join(out)

    magic_link = f"{portal_url.rstrip('/')}/?course={quote_plus(course_name)}&level={quote_plus(level)}&auto_report=1" if portal_url else ""
    cta = f"<div style='text-align:center;margin-top:18px;'><a href='{magic_link}' target='_blank' style='background:#14345c;color:#fff;padding:12px 22px;border-radius:6px;font-weight:700;font-size:13px;text-decoration:none;display:inline-block;'>📊 Generate Single-Sheet Report for All Syllabus Sections &rarr;</a></div>" if magic_link else ""

    return f"""
    <div style="font-family:Arial,sans-serif;max-width:680px;margin:0 auto;border:1px solid #e2e8f0;border-radius:10px;overflow:hidden;">
      <div style="background:#14345c;padding:20px 24px;color:#fff;">
        <div style="font-size:11px;letter-spacing:1px;text-transform:uppercase;color:#93c5fd;font-weight:700;">{inst_name} &bull; Weekly Syllabus Alert ({level})</div>
        <h2 style="margin:6px 0 0 0;font-size:20px;">{course_name}</h2>
      </div>
      <div style="padding:18px 24px;">
        <h3 style="color:#14345c;font-size:15px;border-bottom:2px solid #e2e8f0;padding-bottom:5px;">🏛️ Subscribed Holdings Highlights</h3>
        {render_list(sub_items, "#14345c")}
        <h3 style="color:#166534;font-size:15px;border-bottom:2px solid #e2e8f0;padding-bottom:5px;margin-top:18px;">🔓 Open Access Highlights</h3>
        {render_list(oa_items, "#166534")}
        <h3 style="color:#7c2d12;font-size:15px;border-bottom:2px solid #e2e8f0;padding-bottom:5px;margin-top:18px;">🌐 Global OpenAlex Highlights</h3>
        {render_list(global_items, "#7c2d12")}
        {cta}
      </div>
    </div>
    """

def main():
    smtp_user = os.environ.get("SMTP_USER", "")
    smtp_pass = os.environ.get("SMTP_PASSWORD", "")
    portal_url = os.environ.get("PORTAL_URL", "")
    mailto = os.environ.get("OPENALEX_EMAIL", "library@university.edu")
    oa_key = os.environ.get("OPENALEX_API_KEY", "")

    if not smtp_user or not smtp_pass or not os.path.exists(CATALOG_FILE) or not os.path.exists(SUBSCRIBERS_FILE):
        print("Missing SMTP credentials or catalog/subscribers JSON. Exiting.")
        return

    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(SUBSCRIBERS_FILE, "r", encoding="utf-8") as f:
        subscribers = json.load(f)

    from_date = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()
    source_ids = catalog.get("source_ids", [])[:50]
    isbns = catalog.get("isbns", [])[:50]
    inst_name = catalog.get("institute_name", "Institutional Library")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=25) as server:
        server.login(smtp_user, smtp_pass)
        for sub in subscribers:
            course = sub.get("course", "")
            mods = catalog.get("courses", {}).get(course, [])
            if not mods:
                continue
            sub_items, oa_items, global_items, seen = [], [], [], set()
            for m in mods[:5]:
                if source_ids:
                    for it in fetch_top_items(m["query"], [f"primary_location.source.id:{'|'.join(source_ids)}", f"from_publication_date:{from_date}"], mailto, oa_key)[:1]:
                        if it["id"] not in seen:
                            it["section"] = m["label"]
                            seen.add(it["id"])
                            sub_items.append(it)
                if isbns:
                    for it in fetch_top_items(m["query"], ["type:book-chapter|book", f"biblio.isbn:{'|'.join(isbns)}", f"from_publication_date:{from_date}"], mailto, oa_key)[:1]:
                        if it["id"] not in seen:
                            it["section"] = m["label"]
                            seen.add(it["id"])
                            sub_items.append(it)
                for it in fetch_top_items(m["query"], ["is_oa:true", f"from_publication_date:{from_date}"], mailto, oa_key)[:1]:
                    if it["id"] not in seen:
                        it["section"] = m["label"]
                        seen.add(it["id"])
                        oa_items.append(it)
                for it in fetch_top_items(m["query"], [f"from_publication_date:{from_date}"], mailto, oa_key)[:1]:
                    if it["id"] not in seen:
                        it["section"] = m["label"]
                        seen.add(it["id"])
                        global_items.append(it)

            html_body = build_email_html(inst_name, course, sub.get("level", "Undergraduate"), portal_url, sub_items[:6], oa_items[:6], global_items[:6])
            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"Weekly Syllabus Reading Digest: {course}"
            msg["From"] = smtp_user
            msg["To"] = sub["email"]
            msg.attach(MIMEText(html_body, "html", "utf-8"))
            server.sendmail(smtp_user, [sub["email"]], msg.as_string())
            print(f"Sent digest to {sub['email']} for {course}")

if __name__ == "__main__":
    main()
