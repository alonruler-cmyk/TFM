# phase2_variable_extraction.py
# Extract all 36 discovered variables from pattern analysis

import pandas as pd
import re
import json

def safe_extract(text, default="N/A"):
    """Safely extract text, handle NaN and empty values"""
    if pd.isna(text) or str(text).strip() in ["N/A", "", "nan"]:
        return "N/A"
    return str(text).lower()

def extract_living_situation_vars(text):
    """Extract 4 living situation variables"""
    text = safe_extract(text)
    
    return {
        "Lives_Alone": "Sí" if any(phrase in text for phrase in ["vive sola", "vive solo"]) else "No",
        "Lives_With_Elderly": "Sí" if any(phrase in text for phrase in ["86 años enfermo", "persona mayor enferma", "enfermo de"]) else "No", 
        "Lives_With_Family": "Sí" if any(phrase in text for phrase in ["esposo", "esposa", "hijo", "hija", "familia"]) else "No",
        "Supervision": "Sí" if any(phrase in text for phrase in ["supervisión", "supervision"]) else "No"
    }

def extract_medication_vars(text):
    """Extract 3 medication variables"""
    text = safe_extract(text)
    
    # Count medications (split by common separators)
    if text == "n/a":
        return {
            "numero_medicamentos": "0",
            "medicamento_con_dosis": "No", 
            "nombre_medicamento": "N/A"
        }
    
    # Clean and split medications
    meds = re.split(r'[,;]\s*|\]\s*\[|\"\s*,\s*\"', text)
    meds = [med.strip().strip('[]"\'') for med in meds if med.strip() and len(med.strip()) > 2]
    
    # Check for dosage
    has_dosage = any(re.search(r'\d+\s*(mg|ml|g)', med) for med in meds)
    
    return {
        "numero_medicamentos": str(len(meds)),
        "medicamento_con_dosis": "Sí" if has_dosage else "No",
        "nombre_medicamento": meds[0] if meds else "N/A"
    }

def extract_diagnosis_vars(text):
    """Extract 8 diagnosis variables"""
    text = safe_extract(text)
    
    return {
        "Enfermedad_cronica": "Sí" if any(word in text for word in ["hipertensión", "dislipemia", "diabetes", "osteoporosis"]) else "No",
        "Tratamiento_ofertado": "Sí" if any(word in text for word in ["audífono", "cataratas", "intervenida", "tratamiento"]) else "No",
        "Condicion_auditiva": "Sí" if any(word in text for word in ["hipoacusia", "audífono", "auditiva"]) else "No",
        "Osteoporosis": "Sí" if "osteoporosis" in text else "No",
        "Artrosis": "Sí" if "artrosis" in text else "No",
        "Memorias_sutiles": "Sí" if any(word in text for word in ["memorias sutiles", "memoria subjetiva"]) else "No",
        "Deterioro_cognitivo": "Sí" if "deterioro cognitivo" in text else "No",
        "Funcion_cognitiva_normal": "Sí" if "función cognitiva" in text else "No"
    }

def extract_family_stressors_vars(text):
    """Extract 3 family stressor variables"""
    text = safe_extract(text)
    
    return {
        "Alzheimer_en_familia": "Sí" if "alzheimer" in text else "No",
        "Cancer_familiar": "Sí" if any(word in text for word in ["cáncer", "cancer", "neoplasia"]) else "No",
        "Demencia_senil_padre": "Sí" if any(phrase in text for phrase in ["padre", "demencia senil"]) else "No"
    }

def extract_complaints_vars(text):
    """Extract 6 complaint variables"""
    text = safe_extract(text)
    
    return {
        "DRHRN": "Sí" if any(phrase in text for phrase in ["recordar hechos recientes", "nombres", "dónde guarda"]) else "No",
        "DPD": "Sí" if any(phrase in text for phrase in ["dormir", "dificultades para dormir"]) else "No", 
        "MemorySubtle": "Sí" if any(phrase in text for phrase in ["memorias sutiles", "memoria subjetiva"]) else "No",
        "MemoryComplaints": "Sí" if any(phrase in text for phrase in ["quejas de memoria", "memoria"]) else "No",
        "ObjectPerceptionChanges": "Sí" if any(phrase in text for phrase in ["cambio de nombres", "apatía", "apático"]) else "No",
        "ObjectLoss": "Sí" if any(phrase in text for phrase in ["pérdida", "objeto cotidiano", "pierden"]) else "No"
    }

def extract_patient_response_vars(text):
    """Extract 3 patient response variables"""
    text = safe_extract(text)
    
    return {
        "CollaborativeAttitude": "Sí" if any(word in text for word in ["colaboradora", "colaborador", "atenta", "atento", "esfuerza"]) else "No",
        "HomeBasedCognitiveStimulation": "Sí" if any(phrase in text for phrase in ["estimulación cognitiva", "domicilio", "casa"]) else "No",
        "MemoryImprovementMaterials": "Sí" if any(phrase in text for phrase in ["cuaderno", "ejercicios", "manual", "recomendaciones"]) else "No"
    }

def extract_evaluator_recommendation_vars(text):
    """Extract 4 evaluator recommendation variables"""
    text = safe_extract(text)
    
    # Determine stimulation type
    stimulation_type = "N/A"
    if "ordenador" in text:
        stimulation_type = "Por ordenador"
    elif "grupal" in text:
        stimulation_type = "Grupal"
    elif "estimulación" in text:
        stimulation_type = "General"
    
    return {
        "Group_inclusion": "Sí" if any(phrase in text for phrase in ["grupo", "inclusión", "estimulación"]) else "No",
        "Annual_evaluation": "Sí" if any(phrase in text for phrase in ["año", "revisión", "revisar"]) else "No",
        "Stimulation_type": stimulation_type,
        "Followup": "Sí" if any(phrase in text for phrase in ["seguimiento", "valorar evolución"]) else "No"
    }

def extract_unrecognized_vars(text):
    """Extract 5 unrecognized variables (skip Age as it exists)"""
    text = safe_extract(text)
    
    return {
        "Quejas_memoria_unrecognized": "Sí" if any(phrase in text for phrase in ["memoria", "recordar", "olvid"]) else "No",
        "Actividad_fisica_reducida": "Sí" if any(phrase in text for phrase in ["actividad física", "reducido", "menos activ"]) else "No",
        "Enfermedades_familiares_neuro": "Sí" if any(phrase in text for phrase in ["familiar", "familia", "alzheimer", "demencia"]) else "No",
        "Lesiones_comida": "Sí" if any(phrase in text for phrase in ["quemado", "comida", "cocina"]) else "No",
        "Antecedentes_neurologicos": "Sí" if any(phrase in text for phrase in ["neurológic", "cognitiv", "ictus"]) else "No"
    }

def main():
    """Main extraction workflow"""
    
    # Load Phase 1 data
    try:
        df = pd.read_csv("fully_automated_medical_data.csv")
        print(f" Loaded {len(df)} records from Phase 1")
    except FileNotFoundError:
        print(" Error: fully_automated_medical_data.csv not found!")
        return
    
    print(" Extracting all 36 discovered variables...")
    print("=" * 60)
    
    # Initialize results with File column for merging
    results = []
    
    for idx, row in df.iterrows():
        # Start with File column for perfect row alignment
        record = {"File": row["File"]}
        
        # Extract from each column
        if "Current Living Situation" in df.columns:
            record.update(extract_living_situation_vars(row.get("Current Living Situation", "")))
        
        if "Medication List" in df.columns:
            record.update(extract_medication_vars(row.get("Medication List", "")))
        
        if "Current Diagnosis" in df.columns:
            record.update(extract_diagnosis_vars(row.get("Current Diagnosis", "")))
        
        if "Family Stressors" in df.columns:
            record.update(extract_family_stressors_vars(row.get("Family Stressors", "")))
        
        if "Complaints Names" in df.columns:
            record.update(extract_complaints_vars(row.get("Complaints Names", "")))
        
        if "Patient Response" in df.columns:
            record.update(extract_patient_response_vars(row.get("Patient Response", "")))
        
        if "Evaluator Recommendation" in df.columns:
            record.update(extract_evaluator_recommendation_vars(row.get("Evaluator Recommendation", "")))
        
        if "unrecognized" in df.columns:
            record.update(extract_unrecognized_vars(row.get("unrecognized", "")))
        
        results.append(record)
    
    # Create Phase 2 DataFrame
    df_phase2 = pd.DataFrame(results)
    
    # Save results
    output_file = "phase2_new_variables.csv"
    df_phase2.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(" Variable extraction complete!")
    print("=" * 60)
    print(f" Output: {output_file}")
    print(f" Records processed: {len(df)}")
    print(f" New variables extracted: {len(df_phase2.columns) - 1}")  # -1 for File column
    print(f" Total columns in Phase 2: {len(df_phase2.columns)}")
    
    # Show variable categories
    var_counts = {
        "Living Situation": 4,
        "Medication Analysis": 3, 
        "Diagnosis Patterns": 8,
        "Family Stressors": 3,
        "Complaint Types": 6,
        "Patient Response": 3,
        "Evaluator Recommendations": 4,
        "Unrecognized Patterns": 5
    }
    
    print(f"\n Variable breakdown:")
    for category, count in var_counts.items():
        print(f"   {category}: {count} variables")
    
    # Show sample of extracted data
    print(f"\n Sample extracted variables:")
    sample_cols = [col for col in df_phase2.columns if col != "File"][:8]
    for col in sample_cols:
        sample_val = df_phase2[col].iloc[0] if len(df_phase2) > 0 else "N/A"
        print(f"   {col}: {sample_val}")
    
    # Create summary
    summary = {
        "extraction_complete": True,
        "input_file": "fully_automated_medical_data.csv",
        "output_file": output_file,
        "records_processed": len(df),
        "variables_extracted": len(df_phase2.columns) - 1,
        "variable_categories": var_counts,
        "ready_for_merge": True,
        "merge_key": "File"
    }
    
    with open("phase2_extraction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n Summary saved: phase2_extraction_summary.json")
    print(f" Ready for merge with Phase 1 using 'File' column as key!")
    
    return df_phase2

if __name__ == "__main__":
    main()