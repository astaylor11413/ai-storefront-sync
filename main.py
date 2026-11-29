import html
import json
import os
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

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
if not api_key:
    raise RuntimeError(f"GEMINI_API_KEY missing or empty in {env_path}")

client = genai.Client(api_key=api_key)
DB_PATH = Path(__file__).resolve().parent / "storefronts.db"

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


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS storefront_syncs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    schema_type = "Restaurant" if menu.business_type.lower() in {"restaurant", "cafe", "deli", "bakery"} else "LocalBusiness"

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
        "areaServed": neighborhood,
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

    html_parts = [
        f"<section aria-label=\"{html.escape(business_name)} Menu\">",
        f"  <h2>{html.escape(business_name)} ({html.escape(neighborhood)}, Brooklyn)</h2>",
        f"  <p><strong>Hours:</strong> {html.escape(hours_text)} | <strong>Phone:</strong> {html.escape(phone)}</p>",
    ]
    for cat, entries in menu_sections_map.items():
        html_parts.append(f"  <h3>{html.escape(cat)}</h3>")
        html_parts.append("  <ul>")
        for e in entries:
            tags = f" [{', '.join(e.dietary_tags)}]" if e.dietary_tags else ""
            price_str = f" — {e.price}" if e.price else ""
            desc_str = f": {e.description}" if e.description else ""
            html_parts.append(
                f"    <li><strong>{html.escape(e.name)}</strong>{html.escape(price_str)}{html.escape(tags)}{html.escape(desc_str)}</li>"
            )
        html_parts.append("  </ul>")
    html_parts.append(f"  <script type=\"application/ld+json\">\n{json_ld_str}\n  </script>")
    html_parts.append("</section>")
    html_snippet = "\n".join(html_parts)

    top_items = ", ".join(f"{i.name} ({i.price})" if i.price else i.name for i in menu.items[:8])
    gbp_summary = (
        f"{business_name} in {neighborhood}, Brooklyn. Hours: {hours_text}. "
        f"Featured menu/offerings: {top_items}. Call {phone} or visit {website_url}."
    )

    return json_ld_str, html_snippet, gbp_summary


@app.get("/")
def serve_ui():
    return FileResponse(Path(__file__).resolve().parent / "index.html")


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
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY missing.")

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

    json_ld_str, html_snippet, gbp_summary = build_artifacts(
        menu=menu,
        business_name=business_name,
        neighborhood=neighborhood,
        address=address,
        phone=phone,
        website_url=website_url,
        hours_text=hours_text,
    )

    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO storefront_syncs (business_name, neighborhood, hours_text, item_count, json_ld_text, html_snippet, gbp_summary, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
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
        "business_name": business_name,
        "item_count": len(menu.items),
        "items": [i.model_dump() for i in menu.items],
        "gbp_summary": gbp_summary,
        "json_ld": json_ld_str,
        "html_snippet": html_snippet,
    }
