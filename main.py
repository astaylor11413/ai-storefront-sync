import html
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
env_path = BASE_DIR / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
if not api_key:
    raise RuntimeError(f"GEMINI_API_KEY missing or empty in {env_path}")

client = genai.Client(api_key=api_key)
DB_PATH = BASE_DIR / "storefronts.db"
EXPORT_DIR = BASE_DIR / "export"
EXPORT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="AI-Readable Storefront & Menu Sync")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class MenuItem(BaseModel):
    category: str = Field(description="Category such as Sandwiches, Coffee, Mains, or Sides")
    name: str = Field(description="Dish or product name")
    price: Optional[str] = Field(default="", description="Price string e.g. $12.50 or Market")
    dietary_tags: List[str] = Field(default_factory=list, description="e.g. vegan, vegetarian, gluten-free, halal")
    description: Optional[str] = Field(default="", description="Short factual summary of ingredients")


class ExtractedMenu(BaseModel):
    business_name: str
    business_type: str = Field(description="e.g. Cafe, Deli, Restaurant, Bakery, Retail Shop")
    currency: str = Field(default="USD")
    items: List[MenuItem]


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower().strip()).strip("-")
    return slug or "storefront-menu"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS storefront_syncs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL,
            business_name TEXT NOT NULL,
            neighborhood TEXT NOT NULL,
            hours_text TEXT NOT NULL,
            item_count INTEGER NOT NULL,
            json_ld_text TEXT NOT NULL,
            html_snippet TEXT NOT NULL,
            gbp_summary TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def build_artifacts(
    menu: ExtractedMenu,
    business_name: str,
    neighborhood: str,
    address: str,
    phone: str,
    website_url: str,
    hours_text: str,
):
    schema_type = (
        "Restaurant"
        if menu.business_type.lower() in {"restaurant", "cafe", "deli", "bakery"}
        else "LocalBusiness"
    )

    menu_sections_map = {}
    for item in menu.items:
        cat = item.category.strip() or "Menu"
        menu_sections_map.setdefault(cat, []).append(item)

    has_menu_section = []
    for cat, entries in menu_sections_map.items():
        has_menu_section.append(
            {
                "@type": "MenuSection",
                "name": cat,
                "hasMenuItem": [
                    {
                        "@type": "MenuItem",
                        "name": e.name,
                        "description": e.description or e.name,
                        **(
                            {
                                "offers": {
                                    "@type": "Offer",
                                    "price": e.price.lstrip("$").strip(),
                                    "priceCurrency": menu.currency,
                                }
                            }
                            if e.price and e.price.lstrip("$").strip().replace(".", "", 1).isdigit()
                            else {}
                        ),
                    }
                    for e in entries
                ],
            }
        )

    json_ld = {
        "@context": "https://schema.org",
        "@type": schema_type,
        "name": business_name,
        "areaServed": f"{neighborhood}, Brooklyn, NY",
        "telephone": phone,
        "url": website_url,
        "address": {
            "@type": "PostalAddress",
            "streetAddress": address,
            "addressLocality": "Brooklyn",
            "addressRegion": "NY",
            "addressCountry": "US",
        },
        "hasMenu": {
            "@type": "Menu",
            "hasMenuSection": has_menu_section,
        },
    }
    json_ld_str = json.dumps(json_ld, indent=2)

    # 1. Embeddable snippet for existing sites
    snippet_parts = [
        f"<section aria-label=\"{html.escape(business_name)} Menu\">",
        f"  <h2>{html.escape(business_name)} ({html.escape(neighborhood)}, Brooklyn)</h2>",
        f"  <p><strong>Hours:</strong> {html.escape(hours_text)} | <strong>Phone:</strong> {html.escape(phone)}</p>",
    ]
    for cat, entries in menu_sections_map.items():
        snippet_parts.append(f"  <h3>{html.escape(cat)}</h3>")
        snippet_parts.append("  <ul>")
        for e in entries:
            tags = f" [{', '.join(e.dietary_tags)}]" if e.dietary_tags else ""
            price_str = f" — {e.price}" if e.price else ""
            desc_str = f": {e.description}" if e.description else ""
            snippet_parts.append(
                f"    <li><strong>{html.escape(e.name)}</strong>{html.escape(price_str)}{html.escape(tags)}{html.escape(desc_str)}</li>"
            )
        snippet_parts.append("  </ul>")
    snippet_parts.append(f"  <script type=\"application/ld+json\">\n{json_ld_str}\n  </script>")
    snippet_parts.append("</section>")
    html_snippet = "\n".join(snippet_parts)

    # 2. Complete standalone GitHub Pages index.html
    sections_html = []
    for cat, entries in menu_sections_map.items():
        cards = []
        for e in entries:
            badges = "".join(
                f"<span class=\"tag\">{html.escape(t)}</span>" for t in e.dietary_tags
            )
            price_html = f"<span class=\"price\">{html.escape(e.price)}</span>" if e.price else ""
            desc_html = f"<p class=\"desc\">{html.escape(e.description)}</p>" if e.description else ""
            cards.append(
                f"""      <div class="item">
        <div class="item-top">
          <span class="item-name">{html.escape(e.name)} {badges}</span>
          {price_html}
        </div>
        {desc_html}
      </div>"""
            )
        sections_html.append(
            f"""    <section class="category">
      <h2>{html.escape(cat)}</h2>
{chr(10).join(cards)}
    </section>"""
        )

    escaped_name = html.escape(business_name)
    escaped_hood = html.escape(neighborhood)
    escaped_addr = html.escape(address)
    escaped_phone = html.escape(phone)
    escaped_hours = html.escape(hours_text)

    standalone_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{escaped_name} — Menu & Hours ({escaped_hood}, Brooklyn)</title>
  <meta name="description" content="Official menu, prices, hours, and location for {escaped_name} at {escaped_addr} in {escaped_hood}, Brooklyn." />
  <style>
    :root {{ --bg: #faf9f6; --card: #ffffff; --ink: #1b201d; --muted: #5a645e; --accent: #1e4d35; --border: #e2e6e3; }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--ink); padding: 28px 16px 64px; line-height: 1.55; }}
    main {{ max-width: 760px; margin: 0 auto; }}
    header {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 24px; margin-bottom: 20px; }}
    h1 {{ font-size: 1.7rem; margin-bottom: 6px; }}
    .meta {{ color: var(--muted); font-size: 0.94rem; }}
    .category {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px 24px; margin-bottom: 16px; }}
    h2 {{ font-size: 1.15rem; color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 12px; }}
    .item {{ padding: 10px 0; border-bottom: 1px dashed var(--border); }}
    .item:last-child {{ border-bottom: none; padding-bottom: 0; }}
    .item-top {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }}
    .item-name {{ font-weight: 600; font-size: 1rem; }}
    .price {{ font-weight: 700; color: var(--accent); white-space: nowrap; }}
    .desc {{ color: var(--muted); font-size: 0.9rem; margin-top: 3px; }}
    .tag {{ display: inline-block; font-size: 0.72rem; font-weight: 600; background: #e9f2ed; color: var(--accent); padding: 1px 7px; border-radius: 999px; margin-left: 6px; vertical-align: middle; }}
    footer {{ text-align: center; color: var(--muted); font-size: 0.82rem; margin-top: 24px; }}
  </style>
  <script type="application/ld+json">
{json_ld_str}
  </script>
</head>
<body>
  <main>
    <header>
      <h1>{escaped_name}</h1>
      <p class="meta">{escaped_addr}, {escaped_hood}, Brooklyn, NY • {escaped_phone}</p>
      <p class="meta" style="margin-top:4px;"><strong>Hours:</strong> {escaped_hours}</p>
    </header>
{chr(10).join(sections_html)}
    <footer>Updated {datetime.utcnow().strftime("%B %Y")} • Machine-readable menu & storefront listing</footer>
  </main>
</body>
</html>
"""

    top_items = ", ".join(f"{i.name} ({i.price})" if i.price else i.name for i in menu.items[:8])
    gbp_summary = (
        f"{business_name} in {neighborhood}, Brooklyn ({address}). Hours: {hours_text}. "
        f"Featured offerings: {top_items}. Call {phone} or view our full menu at {website_url}."
    )

    return json_ld_str, html_snippet, standalone_html, gbp_summary


@app.get("/")
def serve_ui():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/sync-storefront")
async def sync_storefront(
    file: UploadFile = File(...),
    business_name: str = Form("Bushwick Corner Cafe"),
    neighborhood: str = Form("Bushwick"),
    address: str = Form("123 Wyckoff Ave"),
    phone: str = Form("(718) 555-0140"),
    website_url: str = Form("https://example.com"),
    hours_text: str = Form("Mon-Sun 7:00 AM - 7:00 PM"),
):
    raw_bytes = await file.read()
    mime_type = file.content_type or "application/pdf"

    prompt = (
        "Extract every menu item or product listing from this menu/catalog image or PDF. "
        "Include category, item name, price, dietary/feature tags, and a concise description "
        "so AI search assistants and shoppers can read it accurately."
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExtractedMenu,
                temperature=0.1,
            ),
        )
        menu: ExtractedMenu = response.parsed
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Menu extraction failed: {str(e)}")

    slug = slugify(business_name)
    json_ld_str, html_snippet, standalone_html, gbp_summary = build_artifacts(
        menu=menu,
        business_name=business_name,
        neighborhood=neighborhood,
        address=address,
        phone=phone,
        website_url=website_url,
        hours_text=hours_text,
    )

    client_dir = EXPORT_DIR / slug
    client_dir.mkdir(parents=True, exist_ok=True)
    exported_file = client_dir / "index.html"
    exported_file.write_text(standalone_html, encoding="utf-8")

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO storefront_syncs (slug, business_name, neighborhood, hours_text, item_count, json_ld_text, html_snippet, gbp_summary, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            slug,
            business_name,
            neighborhood,
            hours_text,
            len(menu.items),
            json_ld_str,
            html_snippet,
            gbp_summary,
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()

    return {
        "slug": slug,
        "exported_path": f"export/{slug}/index.html",
        "business_name": business_name,
        "item_count": len(menu.items),
        "gbp_summary": gbp_summary,
        "html_snippet": html_snippet,
        "json_ld": json_ld_str,
    }


@app.get("/api/preview/{slug}")
def preview_page(slug: str):
    target = EXPORT_DIR / slugify(slug) / "index.html"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Exported page not found.")
    return FileResponse(target, media_type="text/html")


@app.get("/api/download/{slug}")
def download_page(slug: str):
    target = EXPORT_DIR / slugify(slug) / "index.html"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Exported page not found.")
    return FileResponse(target, media_type="text/html", filename="index.html")
