# phase2_pattern_analysis.py
# Phase 2a: Discover patterns in complex columns to identify new variables

import pandas as pd
import re
import time  # ← ADD THIS
from ollama import Client
import json

# Initialize Ollama
client = Client(host="http://localhost:11434")
MODEL_NAME = "mistral:7b"

def safe_generate(prompt: str, max_retry: int = 2) -> str:
    for _ in range(max_retry):
        try:
            rsp = client.generate(model=MODEL_NAME,
                                  prompt=prompt,
                                  options={"temperature":0.3,"num_predict":1024})
            return rsp["response"].strip()
        except Exception as e:
            print(f"LLM Error: {e}")
            time.sleep(1)
    return ""

def analyze_column_patterns(column_data, column_name):
    """Analyze patterns in a specific column to discover new variables"""
    
    # Filter out N/A and empty values
    valid_data = [str(val) for val in column_data if pd.notna(val) and str(val).strip() not in ["N/A", "", "nan"]]
    
    if len(valid_data) < 2:
        print(f"Not enough data in {column_name} for pattern analysis")
        return {"patterns_found": [], "proposed_variables": []}
    
    # Create sample for LLM analysis (max 10 examples to avoid token limits with 8 columns)
    sample_data = valid_data[:10] if len(valid_data) > 10 else valid_data
    
    prompt = f"""
Analiza estos datos de historias clínicas neuropsicológicas en español del campo "{column_name}".

Encuentra PATRONES COMUNES que nos permitan crear nuevas variables específicas y útiles para análisis estadístico.

DATOS:
{chr(10).join([f"- {item}" for item in sample_data])}

TAREAS:
1. Identifica patrones repetitivos y categorizables
2. Propón variables específicas que podemos extraer
3. Para cada variable, sugiere el tipo de dato (Y/N, número, categoría)

FORMATO DE RESPUESTA - JSON:
{{
  "patterns_found": ["patrón 1", "patrón 2", ...],
  "proposed_variables": [
    {{
      "variable_name": "nombre_variable",
      "description": "descripción",
      "data_type": "Y/N o numeric o categorical",
      "example_extraction": "ejemplo de cómo extraer"
    }}
  ]
}}

JSON:"""

    try:
        response = safe_generate(prompt)
        print(f"\n=== ANALYSIS FOR {column_name} ===")
        print("Raw LLM Response:", response[:500])
        
        # Try to parse JSON
        try:
            # Clean response
            cleaned = response.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"```[a-z]*\n?", "", cleaned)
                cleaned = re.sub(r"\n?```", "", cleaned)
            
            json_match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result
            else:
                print("No JSON found in response")
                return {"patterns_found": [], "proposed_variables": []}
                
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
            return {"patterns_found": [], "proposed_variables": []}
            
    except Exception as e:
        print(f"Error analyzing {column_name}: {e}")
        return {"patterns_found": [], "proposed_variables": []}

def main():
    """Main pattern analysis workflow"""
    
    # Load Phase 1 results
    try:
        df = pd.read_csv("fully_automated_medical_data.csv")
        print(f"Loaded {len(df)} records from Phase 1")
    except FileNotFoundError:
        print("Error: fully_automated_medical_data.csv not found!")
        print("Make sure Phase 1 is complete before running Phase 2")
        return
    
    # Define high-priority columns for analysis (8 columns - optimized for token limits)
    priority_columns = [
        "Current Living Situation",
        "Medication List", 
        "Current Diagnosis",
        "Family Stressors",
        "Complaints Names",
        "Patient Response",
        "Evaluator Recommendation",
        "unrecognized"
    ]
    
    all_discoveries = {}
    
    print("Starting Pattern Discovery Phase...")
    print("=" * 50)
    
    for column in priority_columns:
        if column in df.columns:
            print(f"\n Analyzing: {column}")
            print(f"Non-null values: {df[column].notna().sum()}")
            
            # Show sample data
            sample_vals = df[column].dropna().head(3).tolist()
            print(f"Sample values: {sample_vals}")
            
            # Analyze patterns
            analysis = analyze_column_patterns(df[column], column)
            all_discoveries[column] = analysis
            
            # Print summary
            if analysis and "proposed_variables" in analysis:
                print(f" Found {len(analysis['proposed_variables'])} potential new variables")
                for var in analysis['proposed_variables'][:3]:  # Show first 3
                    print(f"  - {var.get('variable_name', 'unnamed')}: {var.get('description', 'no desc')}")
            else:
                print(" No clear patterns found")
                
        else:
            print(f"  Column '{column}' not found in dataset")
    
    # Save discoveries
    print(f"\n Saving pattern analysis results...")
    
    # Create summary report
    summary = {
        "analysis_date": pd.Timestamp.now().isoformat(),
        "records_analyzed": len(df),
        "columns_analyzed": list(all_discoveries.keys()),
        "total_variables_proposed": sum(len(disc.get("proposed_variables", [])) for disc in all_discoveries.values()),
        "detailed_analysis": all_discoveries
    }
    
    # Save as JSON
    with open("phase2_pattern_discoveries.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    # Create human-readable summary
    with open("phase2_variable_proposals.txt", "w", encoding="utf-8") as f:
        f.write("PHASE 2 - DISCOVERED VARIABLE PROPOSALS\n")
        f.write("=" * 50 + "\n\n")
        
        total_vars = 0
        for column, analysis in all_discoveries.items():
            f.write(f" COLUMN: {column}\n")
            f.write("-" * 30 + "\n")
            
            if analysis and "patterns_found" in analysis:
                f.write("PATTERNS FOUND:\n")
                for pattern in analysis["patterns_found"]:
                    f.write(f"  • {pattern}\n")
                f.write("\n")
            
            if analysis and "proposed_variables" in analysis:
                f.write("PROPOSED NEW VARIABLES:\n")
                for i, var in enumerate(analysis["proposed_variables"], 1):
                    f.write(f"  {i}. {var.get('variable_name', 'unnamed')}\n")
                    f.write(f"     Type: {var.get('data_type', 'unknown')}\n")
                    f.write(f"     Description: {var.get('description', 'N/A')}\n")
                    f.write(f"     Extraction: {var.get('example_extraction', 'N/A')}\n")
                    f.write("\n")
                    total_vars += 1
            
            f.write("\n" + "="*50 + "\n\n")
        
        f.write(f"SUMMARY: {total_vars} new variables proposed across {len(all_discoveries)} columns\n")
    
    print(f" Pattern analysis complete!")
    print(f" Results saved to:")
    print(f"   - phase2_pattern_discoveries.json (detailed)")
    print(f"   - phase2_variable_proposals.txt (human-readable)")
    print(f" Total new variables proposed: {sum(len(disc.get('proposed_variables', [])) for disc in all_discoveries.values())}")
    
    return all_discoveries

if __name__ == "__main__":
    main()