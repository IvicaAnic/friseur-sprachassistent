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
                {"name": "Damenhaarschnitt & Föhnen", "kategorie": "Damen", "dauer_min": 45, "preis": "42 Euro"},
                {"name": "Färben & Schneiden", "kategorie": "Damen", "dauer_min": 90, "preis": "75 Euro"},
                {"name": "Waschen & Legen", "kategorie": "Damen", "dauer_min": 30, "preis": "28 Euro"},
                {"name": "Herrenhaarschnitt", "kategorie": "Herren", "dauer_min": 30, "preis": "25 Euro"},
                {"name": "Herrenhaarschnitt & Bartpflege", "kategorie": "Herren", "dauer_min": 45, "preis": "38 Euro"},
                {"name": "Bartpflege", "kategorie": "Herren", "dauer_min": 20, "preis": "15 Euro"}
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
    erkannte_kategorie: str
    erkannte_leistung: str
    erkannter_tag: str
    vorgeschlagene_zeiten: list[str]
    buchung_bestaetigt: bool
    gebuchte_uhrzeit: str
    kundenname: str

class TextAnfrage(BaseModel):
    frage: str
    aktuelle_kategorie: str = ""
    aktuelle_leistung: str = ""
    aktueller_tag: str = ""
    aktueller_schritt: int = 1

class ManuelleBuchung(BaseModel):
    datum: str
    uhrzeit: str
    leistung: str
    kunde: str = "App-Kunde"

# --- 3. GEMINI LOGIK & AUTOMATISCHE BUCHUNG ---

def verarbeite_kundenwunsch(
    user_text: str,
    aktuelle_kategorie: str = "",
    aktuelle_leistung: str = "",
    aktueller_tag: str = "",
    aktueller_schritt: int = 1
) -> dict:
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

Bisheriger Stand in der App:
- Aktueller Schritt: {aktueller_schritt} (1=Kategorie Damen/Herren, 2=Leistung, 3=Tag & Uhrzeit)
- Bisher gewählte Kategorie: "{aktuelle_kategorie}"
- Bisher gewählte Leistung: "{aktuelle_leistung}"
- Bisher gewählter Tag: "{aktueller_tag}"

Verfügbare Friseur-Leistungen:
{json.dumps(daten["leistungen"], ensure_ascii=False)}

Aktuelle Terminübersicht (nächste 7 Tage):
{chr(10).join(kalender_status)}

Neue Sprach-Eingabe des Kunden (kann kleine Hörfehler der Spracherkennung enthalten, z.B. "Tränen" statt "Föhnen"):
"{user_text}"

Deine Aufgaben (halte dich strikt an diese Logik):
1. Interpretiere die Aussage des Kunden großzügig (auch bei Hörfehlern wie "Damen Haarschnitt Tränen" -> "Damenhaarschnitt & Föhnen").
2. Übernimm bereits bekannte Werte aus dem bisherigen Stand, falls der Kunde sie nicht ändert.
3. Kategorien & Nummern-Logik:
   - Wenn der Kunde "1", "eins", "Damen" oder eine Damen-Leistung nennt: setze 'erkannte_kategorie' auf "Damen".
   - Wenn der Kunde "2", "zwei", "Herren" oder eine Herren-Leistung nennt: setze 'erkannte_kategorie' auf "Herren".
   - Wenn Kategorie "Damen" aktiv ist und der Kunde "3" oder "drei" sagt -> 'erkannte_leistung' = "Damenhaarschnitt & Föhnen".
   - Wenn Kategorie "Damen" aktiv ist und der Kunde "4" oder "vier" sagt -> 'erkannte_leistung' = "Färben & Schneiden".
   - Wenn Kategorie "Damen" aktiv ist und der Kunde "5" oder "fünf" sagt -> 'erkannte_leistung' = "Waschen & Legen".
   - Wenn Kategorie "Herren" aktiv ist und der Kunde "3" oder "drei" sagt -> 'erkannte_leistung' = "Herrenhaarschnitt".
   - Wenn Kategorie "Herren" aktiv ist und der Kunde "4" oder "vier" sagt -> 'erkannte_leistung' = "Herrenhaarschnitt & Bartpflege".
   - Wenn Kategorie "Herren" aktiv ist und der Kunde "5" oder "fünf" sagt -> 'erkannte_leistung' = "Bartpflege".
   - Wenn der Kunde die Leistung direkt beim Namen nennt (z.B. "Damenhaarschnitt und Föhnen" oder "Bartpflege"), trage den exakten Namen aus der Leistungsliste direkt in 'erkannte_leistung' ein (auch wenn er noch in Schritt 1 war!).
4. Dialog-Steuerung:
   - Wenn weder Kategorie noch Leistung bekannt sind: Frage nach Nummer 1 für Damen oder Nummer 2 für Herren.
   - Wenn Kategorie bekannt ist, aber noch KEINE Leistung ('erkannte_leistung' ist leer): Nenne die drei passenden Leistungen mit ihren Nummern (3, 4, 5).
   - Wenn 'erkannte_leistung' bekannt ist, aber noch KEIN Tag ('erkannter_tag' ist leer): Bestätige kurz die gewählte Leistung und frage freundlich, welcher Tag (z. B. heute, morgen oder ein Wochentag) passt.
   - Wenn 'erkannte_leistung' und 'erkannter_tag' (Format YYYY-MM-DD) bekannt sind: Liste alle verfügbaren freien Uhrzeiten dieses Tages in 'vorgeschlagene_zeiten' auf (z.B. ["09:00", "11:00", "15:00"]) und nenne maximal 3 davon freundlich in 'antwort_text'.
   - Wenn der Kunde eine Uhrzeit auswählt oder bestätigt (z.B. "11 Uhr", "nehme ich", "ja bitte"): Setze 'buchung_bestaetigt' auf true, fülle 'erkannter_tag', 'gebuchte_uhrzeit' (HH:MM) und 'erkannte_leistung' aus und bestätige den Termin herzlich.
5. WICHTIG für 'antwort_text': Verwende KEINE Sternchen (*), Rauten (#) oder Aufzählungszeichen, damit die Sprachausgabe flüssig und natürlich vorliest.
"""

    for versuch in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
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
                time.sleep(3)
                continue
            return {
                "status": "error",
                "text": user_text,
                "answer": "Entschuldigung, es gibt gerade eine kurze Störung. Bitte versuchen Sie es noch einmal oder tippen Sie unten auf eine Taste.",
                "ui_data": {}
            }

    if ergebnis.get("buchung_bestaetigt") and ergebnis.get("erkannter_tag") and ergebnis.get("gebuchte_uhrzeit"):
        neuer_termin = {
            "datum": ergebnis["erkannter_tag"],
            "uhrzeit": ergebnis["gebuchte_uhrzeit"],
            "leistung": ergebnis.get("erkannte_leistung") or aktuelle_leistung or "Haarschnitt",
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
            ergebnis["antwort_text"] = f"Entschuldigung, der Termin um {neuer_termin['uhrzeit']} Uhr ist leider schon vergeben. Bitte wählen Sie eine andere freie Uhrzeit."
            ergebnis["buchung_bestaetigt"] = False

    return {
        "status": "ok",
        "text": user_text,
        "answer": ergebnis.get("antwort_text", ""),
        "ui_data": {
            "kategorie": ergebnis.get("erkannte_kategorie", ""),
            "leistung": ergebnis.get("erkannte_leistung", ""),
            "tag": ergebnis.get("erkannter_tag", ""),
            "freie_zeiten": ergebnis.get("vorgeschlagene_zeiten", []),
            "gebucht": ergebnis.get("buchung_bestaetigt", False),
            "gebuchte_uhrzeit": ergebnis.get("gebuchte_uhrzeit", "")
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
        
    daten["gebuchte_termine"].append(buchung.model_dump())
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
    return verarbeite_kundenwunsch(
        anfrage.frage.strip(),
        anfrage.aktuelle_kategorie,
        anfrage.aktuelle_leistung,
        anfrage.aktueller_tag,
        anfrage.aktueller_schritt
    )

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

    return {
        "status": "transcribed",
        "text": user_text
    }
