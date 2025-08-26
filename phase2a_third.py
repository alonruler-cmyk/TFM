"""
PHASE 2A: DATA CLEANING WITH LLM REASONING (FIXED)
==================================================

This version keeps LLM reasoning but fixes the loop issue.
"""

import json
import re
from collections import defaultdict
from ollama import Client
import time
from datetime import datetime

def load_phase1_results(results_file):
    """
    Load Phase 1 results from JSON file.
    """
    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        print(f"✅ Loaded Phase 1 results: {len(results)} patients")
        return results
    except Exception as e:
        print(f"❌ Error loading Phase 1 results: {e}")
        return None

def llm_clean_batch(client, tags_batch, batch_num, total_batches):
    """
    Use LLM to decide which tags to keep/remove for a batch.
    """
    print(f"🧹 Cleaning batch {batch_num}/{total_batches} with LLM reasoning...")
    
    # Prepare tags for LLM analysis
    tags_text = []
    for i, tag in enumerate(tags_batch):
        tag_name = tag.get('tag_name', '')
        tag_value = tag.get('value', '')
        tag_category = tag.get('category', '')
        
        # Convert list values to string
        if isinstance(tag_value, list):
            tag_value_str = ", ".join(str(item) for item in tag_value)
        else:
            tag_value_str = str(tag_value)
        
        tags_text.append(f"{i+1}. {tag_name}: {tag_value_str} ({tag_category})")
    
    tags_summary = "\n".join(tags_text)
    
    prompt = f"""You are an expert medical researcher analyzing tags from patient data.

I have the following tags from patient narratives:

{tags_summary}

CONTEXT - WE ALREADY HAVE THESE VARIABLES:
We have already extracted comprehensive data on:
- All demographic information (age, gender, marital status, education, living situation)
- All cognitive test scores (MMSE, orientation, memory tests, etc.)
- All medication information (names, dosages, families)
- All family history (dementia, cancer, psychiatric conditions by relationship)
- All complaint types (memory, attention, language, etc.)
- All clinical conditions (diabetes, hypertension, etc.)
- All basic medical history

EXCEPTIONS - KEEP THESE EVEN IF WE HAVE THEM:
- Profession/occupation information (we want to analyze this further)
- Living situation details (we want to analyze this further)

YOUR TASK:
1. Analyze each tag and decide if it represents data we ALREADY have comprehensively
2. Keep tags that represent NEW or DIFFERENT information we don't already have
3. Keep profession/occupation and living situation tags regardless
4. Remove tags that duplicate information we already collect

Return your response as a JSON array with this structure:
[
  {{
    "tag_index": 1,
    "keep": true,
    "reason": "explanation of why to keep or remove"
  }}
]

Focus on semantic meaning, not exact word matches. Think about what the tag actually represents."""

    try:
        print(f"🔄 Sending batch {batch_num} to LLM for cleaning...")
        start_time = time.time()
        
        response = client.chat(
            model='mistral',
            messages=[{'role': 'user', 'content': prompt}],
            options={
                'num_predict': 3000,
                'temperature': 0.2,
                'top_p': 0.9
            }
        )
        
        end_time = time.time()
        analysis = response['message']['content']
        
        print(f"✅ LLM cleaning completed in {end_time - start_time:.1f} seconds")
        
        # Parse JSON response
        try:
            start = analysis.find('[')
            end = analysis.rfind(']') + 1
            if start != -1 and end > start:
                json_str = analysis[start:end]
                decisions = json.loads(json_str)
                
                # Apply decisions
                kept_tags = []
                for decision in decisions:
                    tag_index = decision.get('tag_index', 0) - 1  # Convert to 0-based index
                    keep = decision.get('keep', True)
                    
                    if keep and 0 <= tag_index < len(tags_batch):
                        kept_tags.append(tags_batch[tag_index])
                
                print(f"✅ LLM decided to keep {len(kept_tags)}/{len(tags_batch)} tags in batch {batch_num}")
                return kept_tags
            else:
                print(f"⚠️ No JSON array found in batch {batch_num} response")
                return tags_batch  # Keep all if parsing fails
                
        except Exception as e:
            print(f"❌ Error parsing LLM response for batch {batch_num}: {e}")
            return tags_batch  # Keep all if parsing fails
            
    except Exception as e:
        print(f"❌ Error in LLM cleaning for batch {batch_num}: {e}")
        return tags_batch  # Keep all if LLM fails

def clean_phase1_data_with_llm(phase1_results, batch_size=20):
    """
    Clean Phase 1 results using LLM reasoning with loop prevention.
    """
    print(f"🧹 Cleaning {len(phase1_results)} patients with LLM reasoning...")
    
    # Initialize Ollama client
    try:
        client = Client(host="http://localhost:11434")
        print("✅ Ollama client initialized")
    except Exception as e:
        print(f"❌ Failed to initialize Ollama client: {e}")
        return phase1_results, 0, 0
    
    cleaned_results = []
    total_original_tags = 0
    total_kept_tags = 0
    
    # Process each patient individually to avoid loops
    for patient_idx, result in enumerate(phase1_results):
        print(f"\n   Processing patient {patient_idx + 1}/{len(phase1_results)}: {result.get('patient_id', 'unknown')}")
        
        if 'tags' in result and result['tags']:
            original_tags = result['tags']
            total_original_tags += len(original_tags)
            
            print(f"  - Found {len(original_tags)} tags to process")
            
            # Process tags in batches for this patient
            cleaned_tags = []
            patient_batches = (len(original_tags) + batch_size - 1) // batch_size
            
            for i in range(0, len(original_tags), batch_size):
                batch_num = i // batch_size + 1
                
                print(f"    - Processing batch {batch_num}/{patient_batches} ({len(original_tags[i:i + batch_size])} tags)")
                
                batch_tags = original_tags[i:i + batch_size]
                kept_batch_tags = llm_clean_batch(client, batch_tags, batch_num, patient_batches)
                cleaned_tags.extend(kept_batch_tags)
                
                # Add delay between batches to prevent overwhelming
                if batch_num < patient_batches:
                    print("    - Waiting 2 seconds between batches...")
                    time.sleep(2)
            
            total_kept_tags += len(cleaned_tags)
            print(f"  - Kept {len(cleaned_tags)}/{len(original_tags)} tags for this patient")
            
            # Create cleaned result
            cleaned_result = {
                'patient_id': result.get('patient_id', 'unknown'),
                'tags': cleaned_tags
            }
            cleaned_results.append(cleaned_result)
        else:
            # Keep results without tags as is
            cleaned_results.append(result)
            print(f"  - No tags to process for this patient")
        
        # Add delay between patients
        if patient_idx < len(phase1_results) - 1:
            print("  - Waiting 3 seconds between patients...")
            time.sleep(3)
    
    return cleaned_results, total_original_tags, total_kept_tags

def phase2a_data_cleaning(phase1_results_file):
    """
    Phase 2A: Clean and filter Phase 1 data using LLM reasoning.
    """
    
    print("=" * 80)
    print("   PHASE 2A: DATA CLEANING WITH LLM REASONING (FIXED)")
    print("=" * 80)
    print("This version keeps LLM reasoning but fixes the loop issue.")
    print("=" * 80)
    
    # Load Phase 1 results
    print("📂 Loading Phase 1 results...")
    results = load_phase1_results(phase1_results_file)
    if not results:
        print("❌ Failed to load Phase 1 results")
        return None
    
    # Clean the data with LLM reasoning
    print("🧹 Cleaning and filtering data with LLM reasoning...")
    cleaned_results, total_original, total_kept = clean_phase1_data_with_llm(results, batch_size=20)
    
    print(f"\n✅ Cleaning complete:")
    print(f"  - Original tags: {total_original}")
    print(f"  - Kept tags: {total_kept}")
    print(f"  - Removed tags: {total_original - total_kept}")
    print(f"  - Patients processed: {len(cleaned_results)}")
    
    # Create timestamp for unique filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save cleaned results
    output_file = f'phase2a_cleaned_data_{timestamp}.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Phase 2A complete! Cleaned data saved to {output_file}")
    
    # Show sample of kept tags
    print(f"\n📋 SAMPLE OF KEPT TAGS:")
    kept_tags = []
    for result in cleaned_results:
        if 'tags' in result and result['tags']:
            for tag in result['tags']:
                kept_tags.append(tag.get('tag_name', ''))
    
    unique_kept_tags = list(set(kept_tags))
    print(f"  - Total unique kept tag names: {len(unique_kept_tags)}")
    print(f"  - Sample kept tags: {unique_kept_tags[:20]}")
    
    return cleaned_results, output_file

if __name__ == "__main__":
    # You can specify the Phase 1 results file here
    phase1_file = input("Enter the path to Phase 1 results file (or press Enter for latest): ").strip()
    
    if not phase1_file:
        # Find the latest Phase 1 results file
        import glob
        # Look for both naming patterns
        phase1_files = glob.glob("phase1_enhanced_results_*.json") + glob.glob("phase1_discovery_results_*.json") + glob.glob("phase1_fixed_results_*.json")
        if phase1_files:
            phase1_file = max(phase1_files)  # Latest file
            print(f"Using latest Phase 1 results: {phase1_file}")
        else:
            print("❌ No Phase 1 results files found. Please run Phase 1 first.")
            exit(1)
    
    phase2a_data_cleaning(phase1_file)