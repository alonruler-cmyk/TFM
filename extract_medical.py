#  extract_medical.py  ─────────────────────────────────────────────────────────
#  Phase-1 “data-pipe” – local Ollama + regex                                    

import glob, re, unicodedata, time, json, pandas as pd
from docx import Document
from ollama import Client

# ── 0)  Ollama connection & model ────────────────────────────────────────────
client      = Client(host="http://localhost:11434")
MODEL_NAME  = "mistral:7b"          # any tag you have pulled with `ollama pull`

# ── 1)  helpers ──────────────────────────────────────────────────────────────
def normalize_text(s: str) -> str:
    # Normalize whitespace but preserve Spanish characters
    t = unicodedata.normalize("NFKC", s)  # Use NFKC instead
    return re.sub(r"\s+", " ", t).lower()

def safe_generate(prompt: str, max_retry: int = 2) -> str:
    for _ in range(max_retry):
        try:
                rsp = client.generate(model=MODEL_NAME,
                      prompt=prompt,
                      options={"temperature":0.2,"num_predict":2048})
                return rsp["response"].strip()
        except Exception as e:
            time.sleep(1)
    return ""                                    # never crash pipeline

def is_numeric(v: str) -> bool:
    return bool(re.fullmatch(r"[0-9]+(?:[.,][0-9]+)?(?:/[0-9]+)?", str(v).strip()))

EXTRAP_KW = ["extrapolation", "based on", "infer", "estimate"]  # marker words
def tag_extrapolation(v: str) -> str:
    s = str(v)
    if any(k in s.lower() for k in EXTRAP_KW):
        return s.replace("{Extrapolation}", "").strip() + " (extrapolated)"
    return s

def clean_key(k:str) -> str:
    return k.lstrip("-• ").strip()

def validate_and_clean(data: dict) -> dict:
    """Clean up common extraction errors"""
    cleaned = data.copy()
    
    # Fix gender formatting
    if "Gender" in cleaned and cleaned["Gender"] not in ["N/A", ""]:
        gender = str(cleaned["Gender"]).lower()
        if "fem" in gender or "mujer" in gender:
            cleaned["Gender"] = "Mujer"
        elif "masc" in gender or "varón" in gender or "hombre" in gender:
            cleaned["Gender"] = "Varón"
    
    # Fix age formatting - extract just numbers
    for age_field in ["Age", "Age At Visit", "Retirement Age"]:
        if age_field in cleaned and cleaned[age_field] not in ["N/A", ""]:
            age_str = str(cleaned[age_field])
            # Extract just the number
            age_match = re.search(r"(\d+)", age_str)
            if age_match:
                cleaned[age_field] = age_match.group(1)
    
    # Fix date formatting - try to extract real dates
    for date_field in ["Visit Date"]:
        if date_field in cleaned and cleaned[date_field] not in ["N/A", ""]:
            date_str = str(cleaned[date_field])
            # Look for actual date patterns
            date_match = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", date_str)
            if date_match:
                day, month, year = date_match.groups()
                cleaned[date_field] = f"{day.zfill(2)}/{month.zfill(2)}/{year}"
            elif date_str in ["DD/MM/YYYY", "dd/mm/yyyy"]:
                cleaned[date_field] = "N/A"
    
    # Fix family history categories - prevent mixing
    psychiatric_terms = ["esquizofrenia", "depresion", "depresión", "ansiedad", "bipolar"]
    cancer_terms = ["cancer", "cáncer", "neoplasia", "tumor", "carcinoma"]
    dementia_terms = ["alzheimer", "demencia", "dementia"]
    
    # Clean Family Cancer - remove psychiatric conditions
    if "Family Cancer" in cleaned and cleaned["Family Cancer"] not in ["N/A", ""]:
        cancer_text = str(cleaned["Family Cancer"]).lower()
        if any(term in cancer_text for term in psychiatric_terms):
            # Move psychiatric info to right category
            if "Family Psychiatric" in cleaned and cleaned["Family Psychiatric"] == "N/A":
                cleaned["Family Psychiatric"] = cleaned["Family Cancer"]
            cleaned["Family Cancer"] = "N/A"
    
    # Clean Family Psychiatric - remove cancer conditions  
    if "Family Psychiatric" in cleaned and cleaned["Family Psychiatric"] not in ["N/A", ""]:
        psych_text = str(cleaned["Family Psychiatric"]).lower()
        if any(term in psych_text for term in cancer_terms) and not any(term in psych_text for term in psychiatric_terms):
            # Move cancer info to right category
            if "Family Cancer" in cleaned and cleaned["Family Cancer"] == "N/A":
                cleaned["Family Cancer"] = cleaned["Family Psychiatric"]
            cleaned["Family Psychiatric"] = "N/A"
    
    return cleaned

# ── 2)  regex score patterns  (only numeric stuff) ───────────────────────────
score_patterns = {
  "History Number":  [r"(?:historia|nº historia|no historia)[\s:\-]*([a-zA-Z0-9_]+)", r"lias[_\-]?(\d+)"],
  "Visit Date": [
    r"fecha\s+de\s+evaluaci[óo]n.*?(\d{1,2}[/-]\d{1,2}[/-]\d{4})",  # "fecha de evaluación"
    r"fecha\s+de\s+consulta.*?(\d{1,2}[/-]\d{1,2}[/-]\d{4})",       # "fecha de consulta"  
    r"evaluado\s+el.*?(\d{1,2}[/-]\d{1,2}[/-]\d{4})",              # "evaluado el"
    r"consulta\s+del.*?(\d{1,2}[/-]\d{1,2}[/-]\d{4})",             # "consulta del"
    r"(\d{1,2}[/-]\d{1,2}[/-]\d{4})"                              # Fallback: any date
],
  "OMI Number":      [r"(?:omi|cip|nº omi)\s*[:\-]?\s*(\w+)"],
  "MMSE":            [r"(?:mmse|minimental).*?(\d{1,2})\s*/\s*30"],
  "7MS Total":       [r"puntuacion total.*?(\d{1,3})", r"(\d{1,3})/89"],
  "7MS Percentile":  [r"percentil.*?(\d{1,3})"],
  "Orientation temporo-espacial": [r"orientacion temporo[-\s]espacial.*?(\d{1,3})"],
  "Memoria Visual Libre":         [r"memoria visual libre.*?(\d{1,2})"],
  "Memoria Claves":               [r"claves.*?(\d{1,2})"],
  "Memoria Total":                [r"total.*?memoria.*?(\d{1,2})"],
  "Fluidez Categorial":           [r"fluidez categorial.*?(\d{1,2})"],
  "Test del Reloj":               [r"test del reloj.*?(\d{1,2})"],
  "GDS":                          [r"gds[-\s]?depresion.*?(\d{1,2})"],
  "Pfeffer-FAQ":                  [r"(?:pfeffer|faq).*?(\d{1,2})"],
  "Trail Making A":               [r"tmt\s*a[:\s]+(\d{1,3})"],
  "Trail Making B":               [r"tmt\s*b[:\s]+(\d{1,3})"],
  "STROOP - P":                   [r"P\s*=\s*(\d{1,3})"],
  "STROOP - C":                   [r"C\s*=\s*(\d{1,3})"],
  "STROOP - PC":                  [r"PC\s*=\s*(\d{1,3})"],
  "STROOP - Interferencia":       [r"interferencia\s*=\s*([-0-9,\.]+)"],
  "PIENB - Repetición":           [r"repeticion verbal.*?(\d{1,2})"],
  "PIENB - Comprensión Oral":     [r"comprension ordenes orales.*?(\d{1,2})"],
  "PIENB - Comprensión Escrita":  [r"comprension ordenes escritas.*?(\d{1,2})"],
  "PIENB - Secuencia Posturas":   [r"secuencia de posturas.*?(\d{1,2})"],
  "PIENB - Semejanza-Abstracción":[r"semejanza[-\s]abstraccion.*?(\d{1,2})"],
  "Lista Inmediato":              [r"aprendizaje inmediato.*?(\d{1,2})"],
  "Lista Total":                  [r"recuerdo total.*?(\d{1,2})"],
  "Lista Demorado":               [r"recuerdo demorado.*?(\d{1,2})"],
  "Lista Reconocimiento":         [r"reconocimiento.*?(\d{1,2})"],
  "Textos Inmediato":             [r"unidades recuerdo inmediato.*?(\d{1,2})"],
  "Textos Demorado":              [r"unidades recuerdo demorado.*?(\d{1,2})"],
  "Temas Inmediato":              [r"temas recuerdo inmediato.*?(\d{1,2})"],
  "Temas Demorado":               [r"temas recuerdo demorado.*?(\d{1,2})"],
  "Dígitos Total":                [r"d[ií]gitos.*total.*?(\d{1,2})"],
  "Dígitos Directos":             [r"directos.*?(\d{1,2})"],
  "Dígitos Inversos":             [r"inversos.*?(\d{1,2})"],
  "Go-No-Go Errores 1":           [r"go[-\s]?no[-\s]?go.*?fase 1.*?(\d+)"],
  "Go-No-Go Errores 2":           [r"go[-\s]?no[-\s]?go.*?fase 2.*?(\d+)"],
  "Boston Denominación":          [r"denominacion de boston.*?(\d{1,2})"],
  "FAS - F":                      [r"\bF[:]\s*(\d{1,2})"],
  "FAS - A":                      [r"\bA[:]\s*(\d{1,2})"],
  "FAS - S":                      [r"\bS[:]\s*(\d{1,2})"],
  "Frutas":                       [r"frutas.*?(\d{1,2})"],
  "Animales":                     [r"animales.*?(\d{1,2})"],
  "Nombres":                      [r"nombres.*?(\d{1,2})"],
  "Gesto Simbólico":              [r"gesto simbolico.*?(\d{1,2})"],
  "Imitación Postural":           [r"imitacion postural.*?(\d{1,2})"],
  "Copia Fig Directa":            [r"copia de figuras.*?directa.*?(\d{1,2})"],
  "Copia Fig Tiempo":             [r"copia de figuras.*?tiempo.*?(\d{1,2})"],
  "Fig Superpuesta Directa":      [r"figuras superpuestas.*?directa.*?(\d{1,2})"],
  "Fig Superpuesta Tiempo":       [r"figuras superpuestas.*?tiempo.*?(\d{1,2})"],
}

def extract_scores(doc: Document) -> dict:
    """return {'MMSE': '26', '7MS Total': '54', … }"""
    pieces = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                pieces.append(cell.text)
    joined = normalize_text(" ".join(pieces))
    out = {}
    for fld, pats in score_patterns.items():
        for pat in pats:
            m = re.search(pat, joined)
            if m:
                out[fld] = m.group(1)
                break
    return out


# ── 3)  LLM prompt (qualitative + extrapolations) ────────────────────────────

KEYS = [k.strip() for k in open("prompt_keys.txt",encoding="utf8").read().split(",") if k.strip()]
KEYS = [k for k in KEYS if k != "File"]  # ← ADD THIS LINE

prompt_template = r"""
Eres un extractor EXTREMADAMENTE preciso de historias clínicas neuropsicológicas en español. 

FORMATO DE RESPUESTA:
- Devuelve ÚNICAMENTE un objeto JSON válido - sin markdown, sin explicaciones
- Usa exactamente estas claves: {keys}
- NO extraigas ni modifiques el campo "File" - mantenlo exactamente como se proporciona

REGLAS DE EXTRACCIÓN:
1. Para información ausente usa "N/A"
2. Para fechas: extrae fechas reales del documento, NO inventes fechas, si no hay fecha real usa "N/A"
3. Para edad: solo números (ej: "66", NO "66 años")
4. Para género: usa solo "Varón" o "Mujer" (NO "Femenino")
5. Para inferencias añade " {{Extrapolation}}" al final

INFERENCIAS PERMITIDAS:
- "viuda" → Gender="Mujer", Marital Status="Viuda"
- "varón casado" → Gender="Varón", Marital Status="Casado"
- "84 años" → Age="84"
- "hija/hijo" → inferir género del paciente

CATEGORÍAS MÉDICAS - SÉ PRECISO:
- Family Cancer: SOLO cáncer (ej: "cáncer de colon", "neoplasia")
- Family Psychiatric: SOLO psiquiátrico (ej: "esquizofrenia", "depresión") 
- Family Dementia: SOLO demencia/Alzheimer
- NO mezcles categorías (esquizofrenia NO es cáncer)

MEDICAMENTOS: Lista todos los fármacos mencionados con dosis

EJEMPLOS CORRECTOS:
✓ "Gender": "Mujer"
✓ "Age": "84" 
✓ "Visit Date": "08/01/2010"
✓ "Family Cancer": "Padre cáncer de colon"
✓ "Family Psychiatric": "Hija esquizofrenia"

EJEMPLOS INCORRECTOS:
✗ "Gender": "Femenino"
✗ "Age": "84 años"
✗ "Visit Date": "DD/MM/YYYY"
✗ "Family Cancer": "Una hija esquizofrenia"

INFORME MÉDICO:
{report_text}

JSON:"""

# ── 4)  main loop ────────────────────────────────────────────────────────────
rows = []

for file in glob.glob("*.docx"):
    doc         = Document(file)
    raw         = "\n".join(p.text for p in doc.paragraphs)

    numeric     = extract_scores(doc)            # regex part

    prompt      = prompt_template.format(keys=" ,".join(KEYS),
                                         report_text=raw)
    llm_json    = safe_generate(prompt)
    # ─── DEBUG: show raw LLM output ────────────────────────────────────────
    print("\n----- RAW LLM JSON OUTPUT -----\n", llm_json, "\n-------------------------------\n")
    with open("debug_raw_llm_output.json", "a", encoding="utf8") as debug_fh:
        debug_fh.write(llm_json + "\n")
    # ─────────────────────────────────────────────────────────────────────────

    # Enhanced JSON parsing with fallbacks
    try:
        info = json.loads(llm_json)
    except json.JSONDecodeError:
        # Try to fix common JSON issues
        try:
            # Remove any markdown formatting
            cleaned_json = llm_json.strip()
            if cleaned_json.startswith("```"):
                cleaned_json = re.sub(r"```[a-z]*\n?", "", cleaned_json)
                cleaned_json = re.sub(r"\n?```", "", cleaned_json)
            
            # Try parsing again
            info = json.loads(cleaned_json)
        except json.JSONDecodeError:
            # Last resort: try to extract JSON from the response
            try:
                # Look for JSON-like content between braces
                json_match = re.search(r'\{.*\}', llm_json, re.DOTALL)
                if json_match:
                    info = json.loads(json_match.group())
                else:
                    raise ValueError("No JSON found")
            except:
                print(f"WARNING: Failed to parse JSON for {file}, using fallback")
                info = {k:"N/A" for k in KEYS}
    # ─── DEBUG: show which keys we got and which are missing ─────────────
    print("Extracted keys:", list(info.keys()))
    missing = [k for k in KEYS if k not in info]
    if missing:
        print("Missing keys:", missing)
    # ─────────────────────────────────────────────────────────────────────────

# ─── ENHANCED DEBUG: show detailed extraction info ────────────────────────
    print(f"\n=== DEBUGGING {file} ===")
    print("RAW LLM JSON OUTPUT:", repr(llm_json[:500]))  # First 500 chars
    print("JSON Parse Success:", "SUCCESS" if 'info' in locals() else "FAILED")
    
    if 'info' in locals():
        print("LLM Extracted Fields:", len(info))
        non_na_fields = {k:v for k,v in info.items() if str(v).strip() not in ["N/A", "", "null", "None"]}
        print("Non-N/A Fields:", len(non_na_fields))
        print("Sample extracted data:", dict(list(non_na_fields.items())[:5]))
    
    print("Numeric Regex Found:", len(numeric))
    print("Regex Fields:", list(numeric.keys())[:10])
    # ────────────────────────────────────────────────────────────────────────
# post-process extrapolations
    info = {k: tag_extrapolation(v) if isinstance(v,str) else v
            for k,v in info.items()}

    # Apply validation and cleaning
    info = validate_and_clean(info)

    # merge with enhanced priority logic
    merged = {"File": file}  # Store original filename PROTECTED

    # Then add LLM data BUT protect File column
    for k,v in info.items():
        k = clean_key(k)
        if k and v and str(v).strip() not in ["N/A", "", "null", "None"] and k != "File":  # ← SKIP File column
            merged[k] = v
    
    # FORCE protect File column from LLM overwrite
    merged["File"] = file  # ← ADD THIS LINE to override any LLM corruption

    # Then, let numeric regex override when both exist and regex is numeric
    for k,v in numeric.items():
        k = clean_key(k)
        if k and v:
            # If regex found numeric data, it always wins
            if is_numeric(v):
                merged[k] = v
            # If no existing data, use regex result regardless
            elif k not in merged or merged[k] == "N/A":
                merged[k] = v

    # guarantee every expected key exists
    for k in KEYS: 
        k = clean_key(k)
        merged.setdefault(k, "N/A")
    for k in score_patterns.keys(): 
        k = clean_key(k)
        merged.setdefault(k, "N/A")

    # Enhanced "unrecognized" processing - filter noise but keep data
    cleaned = normalize_text(raw)
    
    # DON'T remove extracted values - this was destroying content
    # Instead, keep the original text to preserve anime/space/teeth additions
    # (We can clean this later if needed)
    
    # Filter out obvious formatting noise but keep medical content
    noise_patterns = [
        r"en madrid,?\s*a\s*\d+\s*de\s*\w+\s*de\s*\d+",  # date signatures
        r"informe de consulta",
        r"anexo de resultados",
        r"pruebas aplicadas",
        r"puntuaci[oó]n obtenida",
        r"valoraci[oó]n",
        r"percentiles?",
        r"puntos? de corte",
        r"tests?",
    ]
    
    for pattern in noise_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    
    # Keep substantial unrecognized content (more than just numbers/dates)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > 50:  # Only keep if substantial content remains
        merged["unrecognized"] = cleaned[:1000]  # Increased from 150
    else:
        merged["unrecognized"] = "N/A"

# ─── DEBUG: Final merge results ─────────────────────────────────────────
    final_non_na = {k:v for k,v in merged.items() if str(v) != "N/A"}
    print("Final merged non-N/A fields:", len(final_non_na))
    print("Sample final data:", dict(list(final_non_na.items())[:5]))
    print("=== END DEBUG ===\n")
    # ─────────────────────────────────────────────────────────────────────────

    rows.append(merged)

# ── 5)  dump csv ─────────────────────────────────────────────────────────────
pd.DataFrame(rows).to_csv("fully_automated_medical_data.csv", index=False)
print("\nFinished - see fully_automated_medical_data.csv")
