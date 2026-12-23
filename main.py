from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

app = FastAPI()
client = genai.Client()

DB_FILE = "termine.json"
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

# --- 1. DATENBANK-VERWALTUNG (JSON) ---

def lade_daten():
    """Lädt Leistungen und Termine oder erstellt initiale Demo-Daten."""
    if not os.path.exists(DB_FILE):
        heute = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d")
        morgen = (datetime.now(ZoneInfo("Europe/Berlin")) + timedelta(days=1)).strftime("%Y-%m-%d")
        daten = {
            "oeffnungszeiten": ["09:00", "10:00", "11:00", "12:00", "14:00", "15:00", "16:00", "17:00"],
            "leistungen": [
                {"name": "Damenhaarschnitt & Föhnen", "dauer_min": 45, "preis": "42 Euro"},
                {"name": "Färben & Schneiden", "dauer_min": 90, "preis": "75 Euro"},
                {"name": "Waschen & Legen", "dauer_min": 30, "preis": "28 Euro"},
                {"name": "Herrenhaarschnitt", "dauer_min": 30, "preis": "25 Euro"},
                {"name": "Herrenhaarschnitt & Bartpflege", "dauer_min": 45, "preis": "38 Euro"},
                {"name": "Bartpflege", "dauer_min": 20, "preis": "15 Euro"}
            ],
            "gebuchte_termine": [
                {"datum": heute, "uhrzeit": "10:00", "leistung": "Herrenhaarschnitt", "kunde": "Herr Müller"},
                {"datum": heute, "uhrzeit": "14:00", "leistung": "Damenhaarschnitt & Föhnen", "kunde": "Frau Schmidt"},
                {"datum": morgen, "uhrzeit": "11:00", "leistung": "Bartpflege", "kunde": "Herr Weber"}
            ]
        }
        speichere_daten(daten)
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def speichere_daten(daten):
    """Speichert Änderungen direkt in termine.json."""
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)

# --- 2. PYDANTIC MODELLE ---

class FriseurAntwort(BaseModel):
    antwort_text: str
    erkannte_leistung: str
    erkannter_tag: str
    vorgeschlagene_zeiten: list[str]
    buchung_bestaetigt: bool
    gebuchte_uhrzeit: str
    kundenname: str

class TextAnfrage(BaseModel):
    frage: str

class ManuelleBuchung(BaseModel):
    datum: str
    uhrzeit: str
    leistung: str
    kunde: str = "App-Kunde"

# --- 3. GEMINI LOGIK & AUTOMATISCHE BUCHUNG ---

def verarbeite_kundenwunsch(user_text: str) -> dict:
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    wochentag = WOCHENTAGE[jetzt.weekday()]
    heute_str = f"{wochentag}, {jetzt.strftime('%Y-%m-%d (%d.%m.%Y), %H:%M')} Uhr"
    
    daten = lade_daten()
    
    kalender_status = []
    for i in range(7):
        tag_dt = jetzt + timedelta(days=i)
        tag_iso = tag_dt.strftime("%Y-%m-%d")
        tag_name = WOCHENTAGE[tag_dt.weekday()]
        
        if tag_name == "Sonntag":
            kalender_status.append(f"{tag_name} ({tag_iso}): Geschlossen")
            continue
            
        belegt = [t["uhrzeit"] for t in daten["gebuchte_termine"] if t["datum"] == tag_iso]
        frei = [z for z in daten["oeffnungszeiten"] if z not in belegt]
        kalender_status.append(f"{tag_name} ({tag_iso}): Freie Zeiten -> {', '.join(frei) if frei else 'Ausgebucht'}")

    prompt = f"""Du bist ein sehr freundlicher, geduldiger Sprachassistent für einen Friseursalon. Deine Kunden sind oft ältere Menschen.
Aktuelles Datum und Uhrzeit: {heute_str}.

Verfügbare Friseur-Leistungen:
{json.dumps(daten["leistungen"], ensure_ascii=False)}

Aktuelle Terminübersicht (nächste 7 Tage):
{chr(10).join(kalender_status)}

Deine Aufgaben:
1. Analysiere die Aussage des Kunden: "{user_text}"
2. Wenn der Kunde noch keine Leistung genannt hat, frage freundlich danach.
3. Wenn Leistung und Tag klar sind, schlage in 'antwort_text' maximal 3 freie Uhrzeiten vor und liste dieselben Uhrzeiten in 'vorgeschlagene_zeiten' (z.B. ["09:00", "11:00"]).
4. Wenn der Kunde einem konkreten Termin zustimmt (z.B. "Ja, 11 Uhr passt", "Nehme ich", "Bitte buchen"), setze 'buchung_bestaetigt' auf true, trage 'erkannter_tag' (YYYY-MM-DD), 'gebuchte_uhrzeit' (HH:MM) und 'erkannte_leistung' ein, und bestätige die Buchung herzlich.
5. WICHTIG für 'antwort_text': Verwende KEINE Sternchen (*), Rauten (#) oder Aufzählungszeichen, damit die Sprachausgabe flüssig und natürlich vorliest.
"""

    for versuch in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": FriseurAntwort,
                },
            )
            ergebnis = json.loads(response.text)
            break
        except Exception as e:
            if "429" in str(e) and versuch == 0:
                time.sleep(5)
                continue
            return {
                "status": "error",
                "text": user_text,
                "answer": "Entschuldigung, es gibt gerade eine kurze Störung. Bitte versuchen Sie es in ein paar Sekunden noch einmal.",
                "ui_data": {}
            }

    if ergebnis.get("buchung_bestaetigt") and ergebnis.get("erkannter_tag") and ergebnis.get("gebuchte_uhrzeit"):
        neuer_termin = {
            "datum": ergebnis["erkannter_tag"],
            "uhrzeit": ergebnis["gebuchte_uhrzeit"],
            "leistung": ergebnis.get("erkannte_leistung") or "Haarschnitt",
            "kunde": ergebnis.get("kundenname") or "Sprach-Kunde"
        }
        
        bereits_belegt = any(
            t["datum"] == neuer_termin["datum"] and t["uhrzeit"] == neuer_termin["uhrzeit"]
            for t in daten["gebuchte_termine"]
        )
        
        if not bereits_belegt:
            daten["gebuchte_termine"].append(neuer_termin)
            speichere_daten(daten)
        else:
            ergebnis["antwort_text"] = f"Entschuldigung, der Termin um {neuer_termin['uhrzeit']} Uhr wurde gerade eben vergeben. Bitte wählen Sie eine andere freie Uhrzeit."
            ergebnis["buchung_bestaetigt"] = False

    return {
        "status": "ok",
        "text": user_text,
        "answer": ergebnis.get("antwort_text", ""),
        "ui_data": {
            "leistung": ergebnis.get("erkannte_leistung", ""),
            "tag": ergebnis.get("erkannter_tag", ""),
            "freie_zeiten": ergebnis.get("vorgeschlagene_zeiten", []),
            "gebucht": ergebnis.get("buchung_bestaetigt", False)
        }
    }

# --- 4. API ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/salon", response_class=HTMLResponse)
async def serve_salon_ui():
    """Eigene Kalender-Ansicht für die Friseurin im Salon."""
    with open("salon.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/daten")
async def get_salon_daten():
    """Liefert Leistungen und aktuelle Termine an das Frontend."""
    return lade_daten()

@app.post("/buchen")
async def manuell_buchen(buchung: ManuelleBuchung):
    """Endpoint, wenn der Kunde in der App direkt auf einen Zeit-Button tippt."""
    daten = lade_daten()
    bereits_belegt = any(
        t["datum"] == buchung.datum and t["uhrzeit"] == buchung.uhrzeit
        for t in daten["gebuchte_termine"]
    )
    if bereits_belegt:
        return {"status": "error", "answer": "Dieser Termin ist leider schon vergeben."}
        
    daten["gebuchte_termine"].append(buchung.dict())
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank! Ihr Termin für {buchung.leistung} am {buchung.datum} um {buchung.uhrzeit} Uhr ist fest gebucht."
    }

@app.delete("/termin/{datum}/{uhrzeit}")
async def termin_stornieren(datum: str, uhrzeit: str):
    """Ermöglicht der Friseurin, einen Termin wieder freizugeben."""
    daten = lade_daten()
    daten["gebuchte_termine"] = [
        t for t in daten["gebuchte_termine"]
        if not (t["datum"] == datum and t["uhrzeit"] == uhrzeit)
    ]
    speichere_daten(daten)
    return {"status": "ok"}

@app.post("/ask-text")
async def ask_text_endpoint(anfrage: TextAnfrage):
    if not anfrage.frage.strip():
        return {"status": "error", "text": "", "answer": "Bitte sagen oder schreiben Sie Ihren Wunsch."}
    return verarbeite_kundenwunsch(anfrage.frage.strip())

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()
    
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
        
    try:
        user_text = recognizer.recognize_google(audio_data, language="de-DE")
    except sr.UnknownValueError:
        return {
            "status": "error",
            "text": "",
            "answer": "Ich habe Sie leider nicht verstanden. Bitte drücken Sie auf den roten Knopf und sprechen Sie etwas deutlicher."
        }
    except sr.RequestError as e:
        return {
            "status": "error",
            "text": "",
            "answer": f"Es gab ein technisches Problem bei der Spracherkennung: {e}"
        }

    return verarbeite_kundenwunsch(user_text)
