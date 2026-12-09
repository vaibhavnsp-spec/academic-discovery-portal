import os
import json
import smtplib
import datetime
import requests
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

CATALOG_FILE = "institute_catalog.json"
SUBSCRIBERS_FILE = "student_subscribers.json"

def fetch_top_items(query: str, tier: str, source_ids: list, mailto: str, from_date: str):
    filters = ["type:article|review|book-chapter", f"from_publication_date:{from_date}"]
    if tier == "subscribed":
        if not source_ids:
            return []
        filters.append(f"primary_location.source.id:{'|'.join(source_ids[:50])}")
    else:
        filters.append("is_oa:true")

    resp = requests.get(
        "https://api.openalex.org/works",
        params={"search": query, "filter": ",".join(filters), "sort": "relevance_score:desc", "per-page": 3, "mailto": mailto},
        timeout=25
    )
    if resp.status_code != 200:
        return []
    out = []
    for w in resp.json().get("results", []):
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        oa = w.get("open_access") or {}
        doi = w.get("doi") or ""
        out.append({
            "title": w.get("display_name", "Untitled"),
            "publisher": src.get("host_organization_name") or "Academic Publisher",
            "venue": src.get("display_name") or "Book / Journal",
            "year": w.get("publication_year", ""),
            "url": oa.get("oa_url") or loc.get("pdf_url") or doi or "#"
        })
    return out

def main():
    if not os.path.exists(CATALOG_FILE) or not os.path.exists(SUBSCRIBERS_FILE):
        print("Catalog or subscribers file missing; skipping.")
        return

    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    with open(SUBSCRIBERS_FILE, "r", encoding="utf-8") as f:
        subscribers = json.load(f)

    smtp_user = os.environ["SMTP_USER"]
    smtp_pass = os.environ["SMTP_PASSWORD"]
    portal_url = os.environ.get("PORTAL_URL", "")
    mailto = os.environ.get("OPENALEX_EMAIL", smtp_user)
    from_date = (datetime.date.today() - datetime.timedelta(days=365)).isoformat()

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=25) as server:
        server.login(smtp_user, smtp_pass)
        for sub in subscribers:
            course = sub.get("course", "")
            mods = catalog.get("courses", {}).get(course, [])
            if not mods:
                continue
            cards = []
            for m in mods[:5]:
                items = fetch_top_items(m["query"], "subscribed", catalog.get("source_ids", []), mailto, from_date)
                if not items:
                    items = fetch_top_items(m["query"], "open_access", [], mailto, from_date)
                for it in items[:2]:
                    cards.append(
                        f"<div style='padding:10px;border-left:4px solid #14345c;background:#f8fafc;margin-bottom:8px;'>"
                        f"<strong><a href='{it['url']}'>{it['title']}</a></strong><br>"
                        f"<small>{m['label']} &bull; {it['publisher']} ({it['year']})</small></div>"
                    )
            html = (
                f"<div style='font-family:Arial,sans-serif;max-width:640px;'>"
                f"<h2 style='color:#14345c;'>Weekly Syllabus Digest: {course}</h2>"
                f"<p>Curated readings for {catalog.get('institute_name', 'Your Institute')}:</p>"
                f"{''.join(cards)}"
                f"<p><a href='{portal_url}'>Open Live Discovery Portal &rarr;</a></p></div>"
            )
            msg = MIMEMultipart("alternative")
            msg["Subject"] = f"Weekly Syllabus Reading Digest: {course}"
            msg["From"] = smtp_user
            msg["To"] = sub["email"]
            msg.attach(MIMEText(html, "html", "utf-8"))
            server.sendmail(smtp_user, [sub["email"]], msg.as_string())
            print(f"Sent weekly digest to {sub['email']}")

if __name__ == "__main__":
    main()