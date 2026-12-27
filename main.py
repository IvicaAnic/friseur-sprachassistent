from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

app = FastAPI()

# API-Key aus Umgebungsvariablen (GEMINI_API_KEY oder GOOGLE_API_KEY) auslesen
API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
API_KEY_SOURCE = (
    "GEMINI_API_KEY"
    if os.environ.get("GEMINI_API_KEY")
    else ("GOOGLE_API_KEY" if os.environ.get("GOOGLE_API_KEY") else "NICHT_GESETZT")
)
client = genai.Client(api_key=API_KEY) if API_KEY else genai.Client()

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
                {"kategorie": "Damen", "name": "Damenhaarschnitt & Föhnen", "dauer_min": 45, "preis": "42 Euro"},
                {"kategorie": "Damen", "name": "Färben & Schneiden", "dauer_min": 90, "preis": "75 Euro"},
                {"kategorie": "Damen", "name": "Waschen & Legen", "dauer_min": 30, "preis": "28 Euro"},
                {"kategorie": "Herren", "name": "Herrenhaarschnitt", "dauer_min": 30, "preis": "25 Euro"},
                {"kategorie": "Herren", "name": "Herrenhaarschnitt & Bartpflege", "dauer_min": 45, "preis": "38 Euro"},
                {"kategorie": "Herren", "name": "Bartpflege", "dauer_min": 20, "preis": "15 Euro"}
            ],
            "gebuchte_termine": [
                {"datum": heute, "uhrzeit": "10:00", "leistung": "Herrenhaarschnitt", "kunde": "Herr Müller"},
                {"datum": heute, "uhrzeit": "14:00", "leistung": "Damenhaarschnitt & Föhnen", "kunde": "Frau Schmidt"},
                {"datum": morgen, "uhrzeit": "11:00", "leistung": "Bartpflege", "kunde": "Herr Weber"}
            ]
        }
        speichere_daten(daten)
    with open(DB_FILE, "r", encoding="utf-8") as f:
        daten = json.load(f)
    # Abwärtskompatibilität falls alte termine.json ohne "kategorie" existiert
    for l in daten.get("leistungen", []):
        if "kategorie" not in l:
            l["kategorie"] = "Herren" if ("Herren" in l["name"] or "Bart" in l["name"]) else "Damen"
    return daten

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

# --- 3. SCHNELL-ERKENNUNG (OHNE API-CALL FÜR KLARE BEFEHLE) ---

def schnelle_vorverarbeitung(anfrage: TextAnfrage, daten: dict) -> dict | None:
    """Erkennt Ziffern (1-5), Damen/Herren und direkte Leistungsnamen sofort lokal."""
    text = anfrage.frage.strip().lower()
    kat = anfrage.aktuelle_kategorie

    # Wenn Datum oder konkrete Uhrzeit erwähnt wird, an Gemini übergeben
    zeit_woerter = [
        "heute", "morgen", "übermorgen", "montag", "dienstag", "mittwoch",
        "donnerstag", "freitag", "samstag", "uhr", "ja", "nehme", "buchen", "passt"
    ]
    if any(w in text for w in zeit_woerter) or re.search(r"([01]?\d|2[0-3]):[0-5]\d", text):
        return None

    # Direkte Leistungserkennung (inkl. typischer Spracherkennungs-Varianten)
    leistung_treffer = None
    kategorie_treffer = kat

    if any(k in text for k in ["damenhaarschnitt", "damen haarschnitt", "föhnen", "föhn", "tränen"]):
        leistung_treffer = "Damenhaarschnitt & Föhnen"
        kategorie_treffer = "Damen"
    elif any(k in text for k in ["färben", "farbe"]):
        leistung_treffer = "Färben & Schneiden"
        kategorie_treffer = "Damen"
    elif any(k in text for k in ["waschen", "legen"]):
        leistung_treffer = "Waschen & Legen"
        kategorie_treffer = "Damen"
    elif any(k in text for k in ["herrenhaarschnitt", "herren haarschnitt"]) and "bart" in text:
        leistung_treffer = "Herrenhaarschnitt & Bartpflege"
        kategorie_treffer = "Herren"
    elif any(k in text for k in ["herrenhaarschnitt", "herren haarschnitt", "männerschnitt"]):
        leistung_treffer = "Herrenhaarschnitt"
        kategorie_treffer = "Herren"
    elif "bart" in text:
        leistung_treffer = "Bartpflege"
        kategorie_treffer = "Herren"

    # Nummern-Erkennung in Schritt 2 (3, 4, 5)
    if not leistung_treffer and (anfrage.aktueller_schritt == 2 or kat in ["Damen", "Herren"]):
        if re.search(r"(3|drei)", text):
            leistung_treffer = "Damenhaarschnitt & Föhnen" if kat == "Damen" else "Herrenhaarschnitt"
        elif re.search(r"(4|vier)", text):
            leistung_treffer = "Färben & Schneiden" if kat == "Damen" else "Herrenhaarschnitt & Bartpflege"
        elif re.search(r"(5|fünf)", text):
            leistung_treffer = "Waschen & Legen" if kat == "Damen" else "Bartpflege"

    if leistung_treffer:
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": f"Sie haben {leistung_treffer} gewählt. Welcher Tag und welche Uhrzeit passen Ihnen?",
            "ui_data": {
                "kategorie": kategorie_treffer,
                "leistung": leistung_treffer,
                "tag": anfrage.aktueller_tag,
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    # Kategorie-Erkennung (1 / Damen, 2 / Herren)
    if re.search(r"(1|eins|damen|frau|frauen)", text):
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": "Sie haben Damen gewählt. Bitte wählen Sie jetzt: Nummer 3 für Damenhaarschnitt und Föhnen, Nummer 4 für Färben und Schneiden, oder Nummer 5 für Waschen und Legen.",
            "ui_data": {
                "kategorie": "Damen",
                "leistung": "",
                "tag": anfrage.aktueller_tag,
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    if re.search(r"(2|zwei|herren|mann|männer)", text):
        return {
            "status": "ok",
            "text": anfrage.frage,
            "answer": "Sie haben Herren gewählt. Bitte wählen Sie jetzt: Nummer 3 für Herrenhaarschnitt, Nummer 4 für Herrenhaarschnitt und Bartpflege, oder Nummer 5 für Bartpflege.",
            "ui_data": {
                "kategorie": "Herren",
                "leistung": "",
                "tag": anfrage.aktueller_tag,
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    return None

# --- 4. GEMINI LOGIK & AUTOMATISCHE BUCHUNG ---

def verarbeite_kundenwunsch(anfrage: TextAnfrage) -> dict:
    user_text = anfrage.frage.strip()
    daten = lade_daten()

    # 1. Zuerst schnelle lokale Erkennung prüfen
    lokal = schnelle_vorverarbeitung(anfrage, daten)
    if lokal is not None:
        return lokal

    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    wochentag = WOCHENTAGE[jetzt.weekday()]
    heute_str = f"{wochentag}, {jetzt.strftime('%Y-%m-%d (%d.%m.%Y), %H:%M')} Uhr"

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

Bisheriger Gesprächsstand im Frontend:
- Gewählte Kategorie: "{anfrage.aktuelle_kategorie or 'noch offen'}"
- Gewählte Leistung: "{anfrage.aktuelle_leistung or 'noch offen'}"
- Gewählter Tag (YYYY-MM-DD): "{anfrage.aktueller_tag or 'noch offen'}"

Verfügbare Friseur-Leistungen:
{json.dumps(daten["leistungen"], ensure_ascii=False)}

Aktuelle Terminübersicht (nächste 7 Tage):
{chr(10).join(kalender_status)}

Deine Aufgaben:
1. Analysiere die neue Aussage des Kunden: "{user_text}" (beachte mögliche kleine Spracherkennungsfehler wie "Damen Haarschnitt Tränen" = "Damenhaarschnitt & Föhnen").
2. Übernimm bereits bekannte Werte aus dem Gesprächsstand, falls der Kunde sie nicht ändert.
3. Wenn Kategorie und Leistung noch offen sind, frage freundlich nach Damen oder Herren.
4. Wenn der Kunde eine konkrete Leistung nennt (z. B. "Damenhaarschnitt"), setze 'erkannte_kategorie' und 'erkannte_leistung' und frage nach dem gewünschten Tag.
5. Wenn Leistung und Tag klar sind, schlage in 'antwort_text' maximal 3 freie Uhrzeiten vor und liste dieselben Uhrzeiten in 'vorgeschlagene_zeiten' (z.B. ["09:00", "11:00"]).
6. Wenn der Kunde einem konkreten Termin zustimmt oder eine freie Uhrzeit nennt (z.B. "Ja, 11 Uhr passt", "Morgen um 14 Uhr buchen"), setze 'buchung_bestaetigt' auf true, trage 'erkannter_tag' (YYYY-MM-DD), 'gebuchte_uhrzeit' (HH:MM) und 'erkannte_leistung' ein und bestätige die Buchung herzlich.
7. WICHTIG für 'antwort_text': Verwende KEINE Sternchen (*), Rauten (#) oder Aufzählungszeichen, damit die Sprachausgabe flüssig und natürlich vorliest.
"""

    modelle = ["gemini-2.5-flash", "gemini-2.0-flash"]
    ergebnis = None
    letzter_fehler = ""

    for modell in modelle:
        for versuch in range(2):
            try:
                response = client.models.generate_content(
                    model=modell,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": FriseurAntwort,
                    },
                )
                ergebnis = json.loads(response.text)
                break
            except Exception as e:
                letzter_fehler = f"{modell}: {e}"
                print(f"[GEMINI FEHLER] {letzter_fehler}")
                if "429" in str(e) and versuch == 0:
                    time.sleep(2)
                    continue
                break
        if ergebnis is not None:
            break

    if ergebnis is None:
        return {
            "status": "error",
            "text": user_text,
            "answer": "Entschuldigung, die KI-Verbindung ist gerade gestört. Bitte tippen Sie unten auf den gewünschten Tag und die Uhrzeit.",
            "debug_error": letzter_fehler,
            "ui_data": {
                "kategorie": anfrage.aktuelle_kategorie,
                "leistung": anfrage.aktuelle_leistung,
                "tag": anfrage.aktueller_tag,
                "freie_zeiten": [],
                "gebucht": False
            }
        }

    kategorie = ergebnis.get("erkannte_kategorie") or anfrage.aktuelle_kategorie
    leistung = ergebnis.get("erkannte_leistung") or anfrage.aktuelle_leistung
    tag = ergebnis.get("erkannter_tag") or anfrage.aktueller_tag

    if ergebnis.get("buchung_bestaetigt") and tag and ergebnis.get("gebuchte_uhrzeit"):
        neuer_termin = {
            "datum": tag,
            "uhrzeit": ergebnis["gebuchte_uhrzeit"],
            "leistung": leistung or "Haarschnitt",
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
            "kategorie": kategorie,
            "leistung": leistung,
            "tag": tag,
            "freie_zeiten": ergebnis.get("vorgeschlagene_zeiten", []),
            "gebucht": ergebnis.get("buchung_bestaetigt", False)
        }
    }

# --- 5. API ENDPOINTS ---

@app.get("/health")
async def health_check():
    """Debug-Endpunkt: Prüft auf Render, ob der API-Key gesetzt ist und Gemini antwortet."""
    key_vorschau = f"{API_KEY[:6]}...{API_KEY[-4:]}" if API_KEY and len(API_KEY) > 10 else "KEIN_KEY"
    gemini_ok = False
    gemini_fehler = None
    modell_genutzt = None

    for modell in ["gemini-2.5-flash", "gemini-2.0-flash"]:
        try:
            res = client.models.generate_content(
                model=modell,
                contents="Antworte nur mit OK."
            )
            if res.text:
                gemini_ok = True
                modell_genutzt = modell
                gemini_fehler = None
                break
        except Exception as e:
            gemini_fehler = f"{modell}: {str(e)}"

    return {
        "status": "ok" if gemini_ok else "error",
        "api_key_erkannt": bool(API_KEY),
        "api_key_variable": API_KEY_SOURCE,
        "api_key_vorschau": key_vorschau,
        "gemini_verbindung_ok": gemini_ok,
        "aktives_modell": modell_genutzt,
        "gemini_fehler": gemini_fehler
    }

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
    return verarbeite_kundenwunsch(anfrage)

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

    return verarbeite_kundenwunsch(TextAnfrage(frage=user_text))
