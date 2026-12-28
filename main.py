import os
import json
import sqlite3
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Salon Schnittpunkt - Barrierefreie Sprach-Terminbuchung")

DB_PATH = os.environ.get("DB_PATH", "termine.db")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lang TEXT NOT NULL,
            category TEXT NOT NULL,
            service TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'confirmed',
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


init_db()


class ExplainRequest(BaseModel):
    lang: str
    step: int
    category: Optional[str] = None
    service: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None


class BookingRequest(BaseModel):
    lang: str
    category: str
    service: str
    date: str
    time: str


WEEKDAYS_BY_LANG = {
    "de": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"],
    "hr": ["ponedjeljak", "utorak", "srijeda", "četvrtak", "petak", "subota", "nedjelja"],
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "it": ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
}


def format_date_with_weekday(date_str: Optional[str], lang: str) -> str:
    if not date_str:
        return ""
    clean = date_str.strip()
    dt = None
    for fmt in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(clean, fmt)
            break
        except ValueError:
            continue
    if dt is None:
        return clean

    lang_key = lang if lang in WEEKDAYS_BY_LANG else "de"
    weekday_name = WEEKDAYS_BY_LANG[lang_key][dt.weekday()]
    formatted_date = dt.strftime("%d.%m.%Y")
    return f"{weekday_name} {formatted_date}"


FALLBACK_TEXTS = {
    "de": {
        0: "Willkommen beim Salon Schnittpunkt. Diese App hilft Ihnen Schritt für Schritt bei der Terminbuchung und liest Ihnen alles laut vor. Tippen Sie jetzt einfach auf Ihre Sprache.",
        1: "Willkommen im Salon Schnittpunkt. Bitte wählen Sie zuerst aus, ob der Termin für Damen oder für Herren ist. Tippen Sie dazu einfach auf eine der beiden großen Tasten.",
        2: "Sie haben {category} gewählt. Bitte wählen Sie jetzt die gewünschte Leistung aus, zum Beispiel Waschen und Schneiden oder Färben.",
        3: "Sehr gut. Wählen Sie nun im Kalender Ihren Wunschtag aus. Sie können oben auch das Jahr und den Monat wechseln oder zur Jahresübersicht mit allen 12 Monaten umschalten.",
        4: "Sie haben den {date} gewählt. Bitte tippen Sie jetzt auf Ihre Wunsch-Uhrzeit.",
        5: "Fast geschafft! Sie möchten einen Termin für {category}, {service}, am {date} um {time} Uhr buchen. Bitte bestätigen Sie mit Ja oder tippen Sie auf Nein zum Abbrechen.",
        6: "Vielen Dank! Ihr Termin am {date} um {time} Uhr wurde erfolgreich eingetragen. Wir freuen uns auf Ihren Besuch!"
    },
    "hr": {
        0: "Dobrodošli u salon Schnittpunkt. Ova aplikacija vam korak po korak pomaže rezervirati termin i sve vam čita naglas. Sada jednostavno dodirnite svoj jezik.",
        1: "Dobrodošli u salon Schnittpunkt. Molimo prvo odaberite je li termin za žene ili za muškarce. Jednostavno dodirnite jednu od dvije velike tipke.",
        2: "Odabrali ste {category}. Sada odaberite željenu uslugu, na primjer pranje i šišanje ili bojanje.",
        3: "Odlično. Sada u kalendaru odaberite željeni dan. Na vrhu također možete promijeniti godinu i mjesec ili otvoriti godišnji pregled svih 12 mjeseci.",
        4: "Odabrali ste {date}. Sada dodirnite željeno vrijeme termina.",
        5: "Skoro gotovo! Želite rezervirati termin za {category}, {service}, na dan {date} u {time} sati. Molimo potvrdite s Da ili dodirnite Ne za odustajanje.",
        6: "Hvala vam! Vaš termin na dan {date} u {time} sati je uspješno spremljen. Veselimo se vašem dolasku!"
    },
    "en": {
        0: "Welcome to Salon Schnittpunkt. This app guides you step by step through booking an appointment and reads everything aloud. Simply tap your language now.",
        1: "Welcome to Salon Schnittpunkt. First, please choose whether the appointment is for Women or Men by tapping one of the two large buttons.",
        2: "You selected {category}. Now please choose the desired service, such as Wash and Cut or Coloring.",
        3: "Great. Now select your preferred day on the calendar. At the top, you can also change the year and month or switch to the full 12-month year overview.",
        4: "You selected {date}. Please tap on your preferred time slot now.",
        5: "Almost done! You want to book an appointment for {category}, {service}, on {date} at {time}. Please confirm with Yes or tap No to cancel.",
        6: "Thank you! Your appointment on {date} at {time} has been successfully booked. We look forward to seeing you!"
    },
    "it": {
        0: "Benvenuti al Salone Schnittpunkt. Questa app vi guida passo dopo passo nella prenotazione e legge tutto ad alta voce. Ora toccate semplicemente la vostra lingua.",
        1: "Benvenuti al Salone Schnittpunkt. Per prima cosa scegliete se l'appuntamento è per Donna o Uomo toccando uno dei due grandi pulsanti.",
        2: "Avete scelto {category}. Ora scegliete il servizio desiderato, ad esempio Lavaggio e Taglio oppure Colore.",
        3: "Ottimo. Ora selezionate nel calendario il giorno desiderato. In alto potete anche cambiare l'anno e il mese oppure aprire la vista annuale con tutti i 12 mesi.",
        4: "Avete scelto {date}. Ora toccate l'orario che preferite.",
        5: "Quasi fatto! Desiderate prenotare un appuntamento per {category}, {service}, {date} alle ore {time}. Confermate con Sì oppure toccate No per annullare.",
        6: "Grazie mille! Il vostro appuntamento di {date} alle ore {time} è stato registrato con successo. Vi aspettiamo!"
    }
}

LANG_NAMES = {
    "de": "Deutsch (German)",
    "hr": "Kroatisch (Croatian)",
    "en": "Englisch (English)",
    "it": "Italienisch (Italian)"
}


def build_fallback(req: ExplainRequest, date_with_day: str) -> str:
    lang = req.lang if req.lang in FALLBACK_TEXTS else "de"
    tpl = FALLBACK_TEXTS[lang].get(req.step, FALLBACK_TEXTS[lang][1])
    return tpl.format(
        category=req.category or "",
        service=req.service or "",
        date=date_with_day,
        time=req.time or ""
    )


@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/salon", response_class=HTMLResponse)
async def get_salon():
    with open("salon.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/api/explain")
async def api_explain(req: ExplainRequest):
    lang = req.lang if req.lang in LANG_NAMES else "de"
    date_with_day = format_date_with_weekday(req.date, lang)
    fallback_text = build_fallback(req, date_with_day)

    if not GEMINI_API_KEY:
        return JSONResponse({"text": fallback_text, "source": "fallback"})

    step_descriptions = {
        0: "Startseite (Sprachauswahl): Erkläre dem Nutzer ganz kurz in 2 bis 3 freundlichen Sätzen, wie die App funktioniert (Schritt-für-Schritt-Terminbuchung mit großen Tasten und Vorlese-Funktion) und dass er jetzt einfach auf seine Sprache tippen soll.",
        1: "Schritt 1 von 5: Auswahl ob Damen- oder Herrenfriseur.",
        2: f"Schritt 2 von 5: Auswahl der Friseur-Leistung (gewählt: {req.category}).",
        3: f"Schritt 3 von 5: Auswahl von Jahr, Monat und Tag im Kalender (gewählt: {req.category}, {req.service}). Hinweis für den Nutzer: Man kann oben auch das Jahr und den Monat wechseln oder zur Jahresübersicht aller 12 Monate umschalten und dann einen freien Tag antippen.",
        4: f"Schritt 4 von 5: Auswahl der Uhrzeit (gewählt: {req.category}, {req.service}, Datum inklusive Wochentag: {date_with_day}). Nenne das Datum inklusive Wochentag ({date_with_day}) in der Antwort, zum Beispiel: Sie haben den {date_with_day} gewählt.",
        5: f"Schritt 5 von 5: Abschließende Bestätigung mit Ja oder Nein (gewählt: {req.category}, {req.service}, Datum inklusive Wochentag: {date_with_day}, Uhrzeit: {req.time}). Nenne das Datum inklusive Wochentag ({date_with_day}).",
        6: f"Buchung abgeschlossen: Termin am {date_with_day} um {req.time} Uhr für {req.category} ({req.service}) ist bestätigt."
    }

    current_context = step_descriptions.get(req.step, step_descriptions[1])
    prompt = f"""
Du bist ein freundlicher, geduldiger Sprach-Assistent für ältere Menschen in einem Friseursalon ("Salon Schnittpunkt").
Der Nutzer bedient die App ausschließlich über große Tasten auf dem Bildschirm (KEINE Spracheingabe!).
Erkläre in maximal 2 bis 3 kurzen, sehr einfachen und herzlichen Sätzen:
1. Wo sich der Nutzer gerade in der Terminbuchung befindet.
2. Was er jetzt auf dem Bildschirm tun soll (falls es Schritt 3 ist, erwähne unbedingt ausdrücklich, dass man oben auch Jahr und Monat wechseln oder alle 12 Monate im Jahr anzeigen kann).

WICHTIG:
- Antworte ausschließlich in folgender Sprache: {LANG_NAMES[lang]}.
- Wenn ein Datum vorhanden ist, nenne es immer zusammen mit dem Wochentag (z. B. "den {date_with_day}").
- Verwende keine Sonderzeichen, Emojis, Aufzählungen oder Markdown, da der Text direkt vorgelesen wird.
- Sage dem Nutzer NICHT, dass er sprechen soll, sondern dass er auf eine Taste tippen soll.

Aktueller Zustand: {current_context}
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=160,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            text = fallback_text
        return JSONResponse({"text": text, "source": "gemini"})
    except Exception:
        return JSONResponse({"text": fallback_text, "source": "fallback"})


@app.get("/api/booked-slots")
async def get_booked_slots(date: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT time FROM appointments WHERE date = ? AND status = 'confirmed'", (date,))
    rows = c.fetchall()
    conn.close()
    return JSONResponse({"date": date, "booked": [r[0] for r in rows]})


@app.get("/api/appointments")
async def list_appointments():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM appointments ORDER BY date ASC, time ASC, id DESC")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return JSONResponse({"appointments": rows})


@app.post("/api/appointments")
async def create_appointment(booking: BookingRequest):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "SELECT id FROM appointments WHERE date = ? AND time = ? AND status = 'confirmed'",
        (booking.date, booking.time)
    )
    if c.fetchone():
        conn.close()
        raise HTTPException(status_code=409, detail="Dieser Termin ist bereits vergeben.")

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        """
        INSERT INTO appointments (lang, category, service, date, time, status, created_at)
        VALUES (?, ?, ?, ?, ?, 'confirmed', ?)
        """,
        (booking.lang, booking.category, booking.service, booking.date, booking.time, now_iso)
    )
    new_id = c.lastrowid
    conn.commit()
    conn.close()
    return JSONResponse({"id": new_id, "status": "confirmed"})


@app.delete("/api/appointments/{appointment_id}")
async def delete_appointment(appointment_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM appointments WHERE id = ?", (appointment_id,))
    conn.commit()
    conn.close()
    return JSONResponse({"deleted": appointment_id})
