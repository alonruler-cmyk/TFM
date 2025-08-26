"""
PHASE 3B: INTELLIGENT DATA EXTRACTION WITH LLM
==============================================

Single script for Phase 3B that uses Mistral LLM to intelligently extract approved variables 
from the Excel database, creating SPSS-ready CSV output.

KEY FEATURES:
- Uses Mistral LLM for intelligent data extraction (not regex)
- Smart batching to avoid token limits and timeout errors
- Handles N/A values for missing information
- Creates SPSS-ready CSV output
- Processes large variable sets efficiently

AUTHOR: AI Assistant
DATE: 2025
VERSION: 1.0
"""

import json
import pandas as pd
import ollama
import time
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration - User's specific paths
EXCEL_FILEPATH = r"C:\Users\alonr\Downloads\Phase 3 shortened.xlsx"
VARIABLES_FILEPATH = r"C:\Users\alonr\Downloads\TFM\working_scripts\phase3a_approved_variables_20250808_150701.json"

# Processing settings
BATCH_SIZE = 10  # Number of variables to process per batch
MAX_RETRIES = 3  # Maximum number of retries for LLM calls
DELAY_BETWEEN_BATCHES = 1  # Seconds to wait between batches
ENTRY_COLUMN_INDEX = 1  # Column B (index 1) contains the entry text
PROGRESS_UPDATE_INTERVAL = 10  # Update progress every N entries

class Phase3BDataExtraction:
    def __init__(self):
        """Initialize the Phase 3B data extraction system."""
        self.client = ollama.Client()
        self.approved_variables = []
        self.excel_data = None
        self.output_data = None
        
    def load_approved_variables(self, filepath: str) -> List[Dict]:
        """
        Load approved variables from Phase 3A output.
        
        Args:
            filepath (str): Path to approved variables JSON file
            
        Returns:
            List[Dict]: List of approved variables
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            variables = data.get('suggested_variables', [])
            logger.info(f"Loaded {len(variables)} approved variables from {filepath}")
            return variables
        except Exception as e:
            logger.error(f"Error loading approved variables: {e}")
            raise
    
    def load_excel_database(self, filepath: str) -> pd.DataFrame:
        """
        Load the Excel database for processing.
        
        Args:
            filepath (str): Path to Excel database file
            
        Returns:
            pd.DataFrame: Loaded Excel data
        """
        try:
            # Read Excel file
            df = pd.read_excel(filepath)
            logger.info(f"Loaded Excel database: {df.shape[0]} rows, {df.shape[1]} columns")
            logger.info(f"Columns: {list(df.columns)}")
            return df
        except Exception as e:
            logger.error(f"Error loading Excel database: {e}")
            raise
    
    def create_extraction_prompt(self, entry_text: str, variables_batch: List[Dict]) -> str:
        """
        Create a focused prompt for extracting variables from a text entry.
        
        Args:
            entry_text (str): The text entry to analyze
            variables_batch (List[Dict]): Batch of variables to extract
            
        Returns:
            str: Formatted prompt for LLM
        """
        # Create variable descriptions for the batch
        variable_descriptions = []
        for var in variables_batch:
            var_name = var.get('variable_name', '')
            description = var.get('description', '')
            question = var.get('question', '')
            example_values = var.get('example_values', [])
            
            # Format example values
            if isinstance(example_values, list):
                examples = ', '.join([str(v) for v in example_values])
            elif isinstance(example_values, dict):
                examples = ', '.join([f"{k}: {v}" for k, v in example_values.items()])
            else:
                examples = str(example_values)
            
            variable_descriptions.append(f"""
Variable: {var_name}
Description: {description}
Question: {question}
Possible values: {examples}
""")
        
        variables_text = "\n".join(variable_descriptions)
        
        prompt = f"""You are an expert medical data extractor analyzing patient entries for neurodegenerative disease research.

TASK: Extract specific variables from the following patient entry. Use your medical expertise and reasoning to determine the appropriate values.

PATIENT ENTRY:
{entry_text}

VARIABLES TO EXTRACT:
{variables_text}

INSTRUCTIONS:
1. Analyze the text carefully using medical reasoning
2. For each variable, determine the most appropriate value based on the information provided
3. If there is NO INFORMATION about a variable in the text, use "N/A" (not a negative answer)
4. Use the exact variable names and values as specified
5. Return your response in JSON format only

RESPONSE FORMAT:
{{
    "variable_name_1": "value_1",
    "variable_name_2": "value_2",
    ...
}}

IMPORTANT:
- Use "N/A" for missing information, not "No" or "False"
- Be precise with the variable names and values
- Consider medical context and implications
- If information is implied or can be reasonably inferred, use that
- If truly no information exists, use "N/A"

JSON Response:"""
        
        return prompt
    
    def robust_llm_call(self, prompt: str, max_retries: int = None) -> Optional[Dict]:
        """
        Make a robust LLM call with retry logic.
        
        Args:
            prompt (str): Prompt to send to LLM
            max_retries (int): Maximum number of retries (uses config if None)
            
        Returns:
            Optional[Dict]: LLM response or None if failed
        """
        if max_retries is None:
            max_retries = MAX_RETRIES
            
        for attempt in range(max_retries):
            try:
                logger.info(f"Making LLM call (attempt {attempt + 1}/{max_retries})")
                
                response = self.client.chat(
                    model='mistral',
                    messages=[{'role': 'user', 'content': prompt}],
                    options={'temperature': 0.1, 'top_p': 0.9}
                )
                
                # Extract the content
                content = response['message']['content'].strip()
                
                # Try to parse JSON response
                try:
                    # Clean the response to extract JSON
                    if '```json' in content:
                        json_start = content.find('```json') + 7
                        json_end = content.find('```', json_start)
                        json_content = content[json_start:json_end].strip()
                    elif '{' in content and '}' in content:
                        json_start = content.find('{')
                        json_end = content.rfind('}') + 1
                        json_content = content[json_start:json_end]
                    else:
                        json_content = content
                    
                    result = json.loads(json_content)
                    logger.info(f"Successfully parsed LLM response for {len(result)} variables")
                    return result
                    
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON parsing failed on attempt {attempt + 1}: {e}")
                    logger.debug(f"Raw response: {content[:500]}...")
                    
                    if attempt == max_retries - 1:
                        logger.error("Failed to parse JSON response after all retries")
                        return None
                    
                    time.sleep(2 ** attempt)  # Exponential backoff
                    
            except Exception as e:
                logger.warning(f"LLM call failed on attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    logger.error("Failed to get LLM response after all retries")
                    return None
                
                time.sleep(2 ** attempt)  # Exponential backoff
        
        return None
    
    def extract_variables_from_entry(self, entry_text: str, variables: List[Dict], 
                                   batch_size: int = None) -> Dict[str, str]:
        """
        Extract variables from a single entry using batching.
        
        Args:
            entry_text (str): The text entry to analyze
            variables (List[Dict]): All variables to extract
            batch_size (int): Number of variables to process per batch (uses config if None)
            
        Returns:
            Dict[str, str]: Extracted variables and their values
        """
        if batch_size is None:
            batch_size = BATCH_SIZE
            
        results = {}
        
        # Split variables into batches
        for i in range(0, len(variables), batch_size):
            batch = variables[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(variables) + batch_size - 1)//batch_size} ({len(batch)} variables)")
            
            # Create prompt for this batch
            prompt = self.create_extraction_prompt(entry_text, batch)
            
            # Make LLM call
            batch_results = self.robust_llm_call(prompt)
            
            if batch_results:
                results.update(batch_results)
            else:
                # If LLM call failed, set all variables in this batch to N/A
                for var in batch:
                    results[var['variable_name']] = "N/A"
                logger.warning(f"LLM call failed for batch {i//batch_size + 1}, setting variables to N/A")
            
            # Small delay between batches to avoid overwhelming the LLM
            time.sleep(DELAY_BETWEEN_BATCHES)
        
        return results
    
    def process_all_entries(self, excel_data: pd.DataFrame, variables: List[Dict], 
                          batch_size: int = None) -> pd.DataFrame:
        """
        Process all entries in the Excel database.
        
        Args:
            excel_data (pd.DataFrame): Original Excel data
            variables (List[Dict]): Approved variables to extract
            batch_size (int): Number of variables to process per batch (uses config if None)
            
        Returns:
            pd.DataFrame: Original data plus extracted variables
        """
        if batch_size is None:
            batch_size = BATCH_SIZE
            
        # Create a copy of the original data
        output_data = excel_data.copy()
        
        # Add columns for each variable
        for var in variables:
            var_name = var['variable_name']
            output_data[var_name] = "N/A"  # Initialize with N/A
        
        total_entries = len(excel_data)
        logger.info(f"Processing {total_entries} entries with {len(variables)} variables")
        
        for idx, row in excel_data.iterrows():
            logger.info(f"Processing entry {idx + 1}/{total_entries}")
            
            # Get the entry text (using config setting)
            if len(row) > ENTRY_COLUMN_INDEX:
                entry_text = str(row.iloc[ENTRY_COLUMN_INDEX])
            else:
                logger.warning(f"Entry {idx + 1} has insufficient columns, skipping")
                continue
            
            # Skip if entry is empty or NaN
            if pd.isna(entry_text) or entry_text.strip() == '' or entry_text.strip().lower() == 'nan':
                logger.info(f"Entry {idx + 1} is empty, setting all variables to N/A")
                continue
            
            # Extract variables from this entry
            extracted_vars = self.extract_variables_from_entry(entry_text, variables, batch_size)
            
            # Update the output data
            for var_name, value in extracted_vars.items():
                output_data.at[idx, var_name] = value
            
            # Progress update
            if (idx + 1) % PROGRESS_UPDATE_INTERVAL == 0:
                logger.info(f"Completed {idx + 1}/{total_entries} entries ({(idx + 1)/total_entries*100:.1f}%)")
        
        return output_data
    
    def save_results(self, data: pd.DataFrame, output_dir: str = None) -> str:
        """
        Save the results to CSV file.
        
        Args:
            data (pd.DataFrame): Processed data
            output_dir (str): Output directory (optional)
            
        Returns:
            str: Path to saved file
        """
        if output_dir is None:
            output_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Create timestamp for filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"phase3b_extracted_data_{timestamp}.csv"
        filepath = os.path.join(output_dir, filename)
        
        try:
            # Save to CSV
            data.to_csv(filepath, index=False, encoding='utf-8')
            logger.info(f"Saved extracted data to: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"Error saving results: {e}")
            raise
    
    def run_phase3b_extraction(self) -> str:
        """
        Run the complete Phase 3B extraction process.
        
        Returns:
            str: Path to output CSV file
        """
        logger.info("=" * 80)
        logger.info("🚀 PHASE 3B: INTELLIGENT DATA EXTRACTION WITH LLM")
        logger.info("=" * 80)
        
        try:
            # Load approved variables
            logger.info("📂 Loading approved variables...")
            variables = self.load_approved_variables(VARIABLES_FILEPATH)
            
            # Load Excel database
            logger.info("📂 Loading Excel database...")
            excel_data = self.load_excel_database(EXCEL_FILEPATH)
            
            # Process all entries
            logger.info("🔍 Processing entries with LLM...")
            output_data = self.process_all_entries(excel_data, variables, BATCH_SIZE)
            
            # Save results
            logger.info("💾 Saving results...")
            output_file = self.save_results(output_data)
            
            # Print summary
            logger.info("=" * 80)
            logger.info("📊 PHASE 3B SUMMARY")
            logger.info("=" * 80)
            logger.info(f"📈 Total entries processed: {len(output_data)}")
            logger.info(f"🔍 Variables extracted: {len(variables)}")
            logger.info(f"📄 Output file: {output_file}")
            logger.info(f"✅ Phase 3B completed successfully!")
            
            return output_file
            
        except Exception as e:
            logger.error(f"❌ Phase 3B failed: {e}")
            raise

def main():
    """
    Main function to run Phase 3B.
    """
    print("=" * 80)
    print("🚀 PHASE 3B: INTELLIGENT DATA EXTRACTION WITH LLM")
    print("=" * 80)
    print(f"📂 Excel file: {EXCEL_FILEPATH}")
    print(f"📂 Variables file: {VARIABLES_FILEPATH}")
    print(f"⚙️ Batch size: {BATCH_SIZE}")
    print("=" * 80)
    
    # Initialize the extraction system
    extractor = Phase3BDataExtraction()
    
    try:
        # Run the extraction
        output_file = extractor.run_phase3b_extraction()
        
        print(f"\n✅ Phase 3B completed successfully!")
        print(f"📄 Output file: {output_file}")
        print(f"🎯 Ready for SPSS analysis!")
        
    except Exception as e:
        print(f"❌ Phase 3B failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    main()
