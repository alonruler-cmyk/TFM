"""
PHASE 1: ENHANCED VERSION WITH AUTOMATED BATCHING AND RETRY LOGIC
================================================================

This version implements a hybrid solution with:
- Increased token limit (4000)
- Automated batching (3 patients per batch)
- Automatic retry logic for failed patients
- Progress saving after each batch
- No manual intervention required

AUTHOR: AI Assistant
DATE: 2025
VERSION: 1.2 (Enhanced)
"""

import pandas as pd
from ollama import Client
import json
import time
import re
import os
from datetime import datetime

def improved_json_parsing(analysis):
    """
    Much more robust JSON parsing with multiple fallback strategies.
    """
    print(f"🔍 Attempting to parse JSON from {len(analysis)} characters...")
    
    # Strategy 1: Try to find complete JSON structure
    try:
        start = analysis.find('{')
        if start == -1:
            raise ValueError("No JSON structure found")
        
        # Find the matching closing brace
        brace_count = 0
        end = -1
        for i in range(start, len(analysis)):
            if analysis[i] == '{':
                brace_count += 1
            elif analysis[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    end = i + 1
                    break
        
        if end != -1:
            json_str = analysis[start:end]
            parsed_result = json.loads(json_str)
            print(f"✅ Strategy 1 succeeded with {len(parsed_result.get('tags', []))} tags")
            return parsed_result
        else:
            raise ValueError("Incomplete JSON structure")
            
    except Exception as e:
        print(f"⚠️ Strategy 1 failed: {e}")
    
    # Strategy 2: Try to extract and fix JSON
    try:
        # Look for JSON-like patterns and try to fix them
        json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        matches = re.findall(json_pattern, analysis)
        
        if matches:
            # Try the longest match
            longest_match = max(matches, key=len)
            # Fix common JSON issues
            fixed_json = longest_match.replace("'", '"')  # Replace single quotes
            fixed_json = re.sub(r',\s*}', '}', fixed_json)  # Remove trailing commas
            fixed_json = re.sub(r',\s*]', ']', fixed_json)  # Remove trailing commas in arrays
            
            parsed_result = json.loads(fixed_json)
            print(f"✅ Strategy 2 succeeded with {len(parsed_result.get('tags', []))} tags")
            return parsed_result
        else:
            raise ValueError("No JSON patterns found")
            
    except Exception as e:
        print(f"⚠️ Strategy 2 failed: {e}")
    
    # Strategy 3: Manual reconstruction from response content
    try:
        # Look for specific patterns in the response
        patient_id_match = re.search(r'"patient_id"\s*:\s*"([^"]+)"', analysis)
        tags_match = re.search(r'"tags"\s*:\s*\[(.*?)\]', analysis, re.DOTALL)
        
        if patient_id_match and tags_match:
            patient_id = patient_id_match.group(1)
            tags_text = tags_match.group(1)
            
            # Try to extract individual tag objects
            tag_pattern = r'\{[^{}]*\}'
            tag_matches = re.findall(tag_pattern, tags_text)
            
            tags = []
            for tag_match in tag_matches:
                try:
                    # Clean up the tag JSON
                    clean_tag = tag_match.replace("'", '"')
                    clean_tag = re.sub(r',\s*}', '}', clean_tag)
                    tag_obj = json.loads(clean_tag)
                    tags.append(tag_obj)
                except:
                    continue
            
            if tags:
                result = {
                    "patient_id": patient_id,
                    "tags": tags
                }
                print(f"✅ Strategy 3 succeeded with {len(tags)} tags")
                return result
            else:
                raise ValueError("No valid tags found")
        else:
            raise ValueError("Could not extract patient_id or tags")
            
    except Exception as e:
        print(f"⚠️ Strategy 3 failed: {e}")
    
    # Strategy 4: Last resort - try to extract any structured information
    try:
        lines = analysis.split('\n')
        patient_id = None
        tags = []
        
        for line in lines:
            line = line.strip()
            if 'patient_id' in line.lower():
                id_match = re.search(r'["\']([^"\']+\.docx?)["\']', line)
                if id_match:
                    patient_id = id_match.group(1)
            
            # Look for tag-like information
            if any(keyword in line.lower() for keyword in ['tag_name', 'value', 'category']):
                tag_info = {}
                
                # Extract tag name
                name_match = re.search(r'["\']([^"\']+)["\']\s*:', line)
                if name_match:
                    tag_info['tag_name'] = name_match.group(1)
                
                # Extract value
                value_match = re.search(r':\s*["\']([^"\']+)["\']', line)
                if value_match:
                    tag_info['value'] = value_match.group(1)
                
                if tag_info:
                    tags.append(tag_info)
        
        if patient_id and tags:
            result = {
                "patient_id": patient_id,
                "tags": tags
            }
            print(f"✅ Strategy 4 succeeded with {len(tags)} tags")
            return result
        else:
            raise ValueError("Could not reconstruct patient_id or tags")
            
    except Exception as e:
        print(f"⚠️ Strategy 4 failed: {e}")
    
    print("❌ All parsing strategies failed")
    return None

def separate_medical_conditions(tags):
    """
    Post-process tags to separate grouped medical conditions into individual tags.
    """
    separated_tags = []
    
    for tag in tags:
        tag_name = tag.get('tag_name', '')
        value = tag.get('value', '')
        category = tag.get('category', '')
        confidence = tag.get('confidence', 'medium')
        
        # Check if this tag contains multiple medical conditions
        if any(keyword in tag_name.lower() for keyword in ['personal_history', 'medical_history', 'condition', 'disease', 'disorder']):
            # Split by common separators
            conditions = re.split(r'[,;]', value)
            conditions = [cond.strip() for cond in conditions if cond.strip()]
            
            if len(conditions) > 1:
                # Create separate tags for each condition
                for i, condition in enumerate(conditions):
                    # Create a clean tag name from the condition
                    clean_name = re.sub(r'[^a-zA-Z0-9_]', '_', condition.lower())
                    clean_name = re.sub(r'_+', '_', clean_name).strip('_')
                    
                    separated_tags.append({
                        'tag_name': f"{clean_name}",
                        'value': condition,
                        'category': 'medical_history',
                        'confidence': confidence
                    })
            else:
                # Single condition, keep as is
                separated_tags.append(tag)
        else:
            # Not a medical condition tag, keep as is
            separated_tags.append(tag)
    
    return separated_tags

def process_single_patient_with_retry(client, patient_data, max_retries=2):
    """
    Process a single patient with retry logic.
    
    Args:
        client: Ollama client
        patient_data: Patient data dictionary
        max_retries: Maximum number of retries
        
    Returns:
        dict: Patient results or None if all retries failed
    """
    patient_id = patient_data.get('patient_id', 'unknown')
    narrative = patient_data.get('narrative', '')
    
    for attempt in range(max_retries):
        try:
            print(f"🔄 Processing {patient_id} (attempt {attempt + 1}/{max_retries})...")
            
            # Discovery-based prompt
            prompt = f"""You are an expert medical researcher analyzing patient narratives for neurodegenerative disease research.

Your task is to read this Spanish medical text and identify ALL meaningful information that could be useful for research analysis. Think like a researcher who wants to extract every possible variable for statistical analysis.

CRITICAL REQUIREMENT: Each medical condition must be a SEPARATE tag. Do NOT group multiple conditions together.

For each piece of information you find, create a tag with:
- A clear, descriptive name for the variable
- The specific value or finding
- The category it belongs to (demographics, medical_history, cognitive, behavioral, treatment, etc.)
- Your confidence level (high/medium/low)

Return your response as a JSON object with this structure:
{{
  "patient_id": "{patient_id}",
  "tags": [
    {{
      "tag_name": "descriptive_name_of_what_you_found",
      "value": "the_specific_value_or_finding",
      "category": "demographics/medical_history/cognitive/behavioral/treatment/etc",
      "confidence": "high/medium/low"
    }}
  ]
}}

Text to analyze: '{narrative}'

IMPORTANT GUIDELINES:
- Extract EVERY piece of information, even if it seems minor
- Use clear, descriptive tag names that would make sense to other researchers
- Be thorough and creative in your analysis
- Don't filter based on perceived importance - extract everything mentioned
- Distinguish between "explicitly negative," "not mentioned," and "contradictory information"
- If information is not mentioned, do NOT create a tag for it
- Each medical condition must be a separate tag for pattern analysis
- Focus on medical, demographic, cognitive, behavioral, and treatment information"""

            start_time = time.time()
            
            response = client.chat(
                model='mistral',
                messages=[{'role': 'user', 'content': prompt}],
                options={
                    'num_predict': 4000,  # Increased token limit
                    'temperature': 0.2,
                    'top_p': 0.9
                }
            )
            
            end_time = time.time()
            analysis = response['message']['content']
            
            print(f"✅ Generated response in {end_time - start_time:.1f} seconds")
            print(f"   Response length: {len(analysis)} characters")
            
            # Parse JSON
            parsed_result = improved_json_parsing(analysis)
            
            # Post-process to separate medical conditions
            if parsed_result and 'tags' in parsed_result:
                original_count = len(parsed_result['tags'])
                separated_tags = separate_medical_conditions(parsed_result['tags'])
                parsed_result['tags'] = separated_tags
                final_count = len(separated_tags)
                print(f"   Post-processing: {original_count} → {final_count} tags")
            
            # Check if we got meaningful results
            if parsed_result and len(parsed_result.get('tags', [])) > 0:
                print(f"✅ Successfully processed {patient_id} with {len(parsed_result.get('tags', []))} tags")
                return parsed_result
            else:
                print(f"⚠️ Attempt {attempt + 1} failed - no tags extracted")
                if attempt < max_retries - 1:
                    print("🔄 Retrying with different approach...")
                    time.sleep(5)  # Wait before retry
                else:
                    print(f"❌ All {max_retries} attempts failed for {patient_id}")
                    return {
                        'patient_id': patient_id,
                        'raw_response': analysis,
                        'tags': [],
                        'parse_error': 'All parsing strategies failed'
                    }
            
        except Exception as e:
            print(f"❌ Error processing {patient_id} (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                print("🔄 Retrying...")
                time.sleep(5)
            else:
                return {
                    'patient_id': patient_id,
                    'error': str(e),
                    'tags': []
                }
    
    return None

def process_batch(client, df_clean, batch_start, batch_end):
    """
    Process a batch of patients.
    
    Args:
        client: Ollama client
        df_clean: Clean dataframe
        batch_start: Start index of batch
        batch_end: End index of batch
        
    Returns:
        list: Results for this batch
    """
    batch_results = []
    
    for idx in range(batch_start, batch_end):
        row = df_clean.iloc[idx]
        narrative = str(row['unrecognized'])
        patient_id = row.get('File', f'Patient_{idx}')
        
        print(f"\n{'='*60}")
        print(f"   Processing Patient {idx+1}: {patient_id}")
        print(f"📄 Text length: {len(narrative)} characters")
        print(f"{'='*60}")
        
        patient_data = {
            'patient_id': patient_id,
            'narrative': narrative
        }
        
        result = process_single_patient_with_retry(client, patient_data, max_retries=2)
        batch_results.append(result)
        
        # Progress indicator
        successful = sum(1 for r in batch_results if r and len(r.get('tags', [])) > 0)
        print(f"\n📊 Batch Progress: {len(batch_results)}/{batch_end - batch_start} patients processed")
        print(f"   Batch Success rate: {successful}/{len(batch_results)} successful")
        
        # Wait between patients in batch
        if idx < batch_end - 1:
            print("⏳ Waiting 3 seconds before next patient...")
            time.sleep(3)
    
    return batch_results

def save_progress(results, timestamp):
    """
    Save progress after each batch.
    
    Args:
        results: Current results
        timestamp: Timestamp for filename
    """
    progress_file = f'phase1_progress_{timestamp}.json'
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"💾 Progress saved to {progress_file}")

def phase1_enhanced():
    """
    Enhanced Phase 1 with automated batching and retry logic.
    """
    
    print("=" * 80)
    print("🚀 ENHANCED PHASE 1: AUTOMATED BATCHING WITH RETRY LOGIC")
    print("=" * 80)
    print("This version processes all patients in automated batches with retry logic.")
    print("=" * 80)
    
    # Initialize Ollama client
    print("🔌 Initializing Ollama client...")
    try:
        client = Client(host="http://localhost:11434")
        print("✅ Ollama client initialized")
    except Exception as e:
        print(f"❌ Failed to initialize Ollama client: {e}")
        return None
    
    # Load your data
    print("   Loading data...")
    try:
        df = pd.read_excel(r"C:\Users\alonr\Downloads\Phase 3 shortened.xlsx")
        df_clean = df[df['unrecognized'].notna() & (df['unrecognized'] != '')].reset_index(drop=True)
        print(f"✅ Loaded {len(df_clean)} patients")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None
    
    # Process all patients in automated batches
    all_results = []
    batch_size = 3
    total_patients = len(df_clean)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"\n🚀 Starting enhanced processing for all {total_patients} patients...")
    print(f"   Batch size: {batch_size} patients")
    print(f"📦 Total batches: {(total_patients + batch_size - 1) // batch_size}")
    
    for batch_start in range(0, total_patients, batch_size):
        batch_end = min(batch_start + batch_size, total_patients)
        batch_num = batch_start // batch_size + 1
        total_batches = (total_patients + batch_size - 1) // batch_size
        
        print(f"\n{'='*80}")
        print(f"   Processing Batch {batch_num}/{total_batches}: patients {batch_start+1}-{batch_end}")
        print(f"{'='*80}")
        
        # Process batch
        batch_results = process_batch(client, df_clean, batch_start, batch_end)
        all_results.extend(batch_results)
        
        # Save progress after each batch
        save_progress(all_results, timestamp)
        
        # Summary for this batch
        batch_successful = sum(1 for r in batch_results if r and len(r.get('tags', [])) > 0)
        print(f"\n📊 Batch {batch_num} Summary:")
        print(f"  - Successful: {batch_successful}/{len(batch_results)}")
        print(f"  - Total tags in batch: {sum(len(r.get('tags', [])) for r in batch_results)}")
        
        # Overall progress
        total_successful = sum(1 for r in all_results if r and len(r.get('tags', [])) > 0)
        print(f"\n📊 Overall Progress: {len(all_results)}/{total_patients} patients processed")
        print(f"📊 Overall Success rate: {total_successful}/{len(all_results)} successful")
        
        # Wait between batches
        if batch_end < total_patients:
            print("⏳ Waiting 10 seconds between batches...")
            time.sleep(10)
    
    # Final save
    output_file = f'phase1_enhanced_results_{timestamp}.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✅ Enhanced Phase 1 complete! Results saved to {output_file}")
    
    # Final summary statistics
    successful = sum(1 for r in all_results if r and len(r.get('tags', [])) > 0)
    total_tags = sum(len(r.get('tags', [])) for r in all_results)
    print(f"📊 Final Statistics:")
    print(f"  - Successful taggings: {successful}/{len(all_results)}")
    print(f"  - Total tags generated: {total_tags}")
    print(f"  - Average tags per patient: {total_tags/len(all_results):.1f}")
    
    # Show results
    print(f"\n   RESULTS:")
    all_tag_names = []
    
    for r in all_results:
        if r and 'tags' in r and r['tags']:
            print(f"\n{r['patient_id']}: {len(r['tags'])} tags")
            for tag in r['tags'][:10]:  # Show first 10 tags per patient
                tag_name = tag.get('tag_name', 'unknown')
                value = tag.get('value', 'unknown')
                category = tag.get('category', 'unknown')
                print(f"  - {tag_name}: {value} ({category})")
                all_tag_names.append(tag_name)
    
    # Analyze discovered variables
    unique_tags = set(all_tag_names)
    print(f"\n   Discovery Analysis:")
    print(f"  - Total unique tag names discovered: {len(unique_tags)}")
    print(f"  - Sample discovered variables: {list(unique_tags)[:15]}")
    
    return all_results

if __name__ == "__main__":
    phase1_enhanced()