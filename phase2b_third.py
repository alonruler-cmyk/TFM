import json
import ollama
import time
import re
import os
from typing import List, Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class Phase2BPatternAnalysis:
    def __init__(self):
        self.client = ollama.Client()
        self.existing_variables = self.load_existing_variables()

    def load_existing_variables(self) -> Dict[str, List[str]]:
        return {
            "demographics": [
                "age", "gender", "marital_status", "education_level", "living_situation",
                "occupation", "employment_status", "income_level"
            ],
            "medical_history": [
                "hypertension", "diabetes", "heart_disease", "stroke_history", "cancer_history",
                "depression", "anxiety", "dementia_family_history", "cancer_family_history",
                "psychiatric_family_history", "medication_list", "allergies"
            ],
            "cognitive": [
                "memory_complaints", "attention_problems", "language_difficulties",
                "visuospatial_problems", "executive_function_problems", "orientation_problems"
            ],
            "behavioral": [
                "sleep_problems", "mood_changes", "personality_changes", "social_withdrawal",
                "apathy", "irritability", "agitation"
            ]
        }

    def load_phase2a_results(self, filepath: str) -> List[Dict[str, Any]]:
        try:
            abs_path = os.path.abspath(filepath)
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            unique_ids = {p.get('patient_id') for p in data}
            logger.info(f"Input file: {abs_path}")
            logger.info(f"Loaded {len(data)} patient records from Phase 2A (unique IDs: {len(unique_ids)})")
            return data
        except Exception as e:
            logger.error(f"Error loading Phase 2A results from {filepath}: {e}")
            raise

    def extract_all_tags(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        all_tags: List[Dict[str, Any]] = []
        for patient in data:
            patient_id = patient.get('patient_id', 'unknown')
            for tag in patient.get('tags', []):
                tag = dict(tag) if isinstance(tag, dict) else {"raw_tag": str(tag)}
                tag['patient_id'] = patient_id
                all_tags.append(tag)
        logger.info(f"Extracted {len(all_tags)} total tags for pattern analysis")
        return all_tags

    def group_tags_by_category(self, tags: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for tag in tags:
            category = tag.get('category', 'other')
            grouped.setdefault(category, []).append(tag)
        logger.info(f"Grouped tags into {len(grouped)} categories")
        return grouped

    def create_pattern_analysis_prompt(self, category: str, tags: List[Dict[str, Any]],
                                       priority_variables: List[str]) -> str:
        tag_summary = []
        for tag in tags:
            tag_name = tag.get('tag_name', tag.get('name', ''))
            value = tag.get('value', tag.get('val', ''))
            patient_id = tag.get('patient_id', '')
            tag_summary.append(f"- {tag_name}: '{value}' (Patient: {patient_id})")

        tag_text = "\n".join(tag_summary[:50])

        prompt = f"""You are an expert medical researcher analyzing patterns in patient data for neurodegenerative disease research.

ANALYZING CATEGORY: {category.upper()}

TAGS IN THIS CATEGORY:
{tag_text}

PRIORITY VARIABLES TO LOOK FOR:
{', '.join(priority_variables)}

EXISTING VARIABLES WE ALREADY HAVE:
- All demographic information (age, gender, marital status, education, living situation)
- All neuropsychological test results
- All medication data (names, doses, families, Y/N)
- All family history (dementia, cancer, psych by relationship)
- All cognitive complaint categorizations
- Basic medical conditions (hypertension, diabetes, heart disease, etc.)

YOUR TASK:
1. Analyze the patterns in the tags above
2. Focus on patterns that suggest NEW variables we DON'T already have
3. Prioritize dichotomous variables (Y/N/NA) over categorical ones
4. Look for evidence of the priority variables listed above
5. For occupation/profession tags, think creatively about derived variables:
   - STEM vs non-STEM; High-stress vs low-stress; Physical vs sedentary; Creative vs analytical;
     Service vs technical; Income level indicators; Job complexity levels

GUIDELINES:
- Only suggest variables with CLEAR EVIDENCE in the tags
- Prefer dichotomous (Y/N/NA) when possible; avoid vague categories
- Each variable must have a clear operational definition suitable for SPSS
- Avoid duplicates of existing variables

For each suggested variable, provide a JSON object with:
- variable_name
- variable_type: "dichotomous" (Y/N/NA), "categorical", "numeric", or "ordinal"
- description
- question
- example_values
- evidence
- approved: true

Respond with a JSON array of such objects (or [] if no clear patterns)."""
        return prompt

    def robust_llm_call(self, prompt: str, max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                response = self.client.chat(
                    model='mistral',
                    messages=[{'role': 'user', 'content': prompt}],
                    options={'num_predict': 2000, 'temperature': 0.3, 'top_p': 0.9}
                )
                content = response['message']['content'].strip()
                if content and len(content) > 10:
                    return content
                logger.warning(f"Attempt {attempt + 1}: Empty/short response")
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
        logger.error("All LLM call attempts failed")
        return ""

    def parse_variables_from_response(self, response: str) -> List[Dict[str, Any]]:
        if not response:
            return []
        # Try direct JSON array
        try:
            m = re.search(r'\[.*\]', response, re.DOTALL)
            if m:
                arr = json.loads(m.group())
                if isinstance(arr, list):
                    return arr
        except Exception:
            pass
        # Strip markdown fences and retry
        try:
            clean = re.sub(r'```json\s*', '', response)
            clean = re.sub(r'```\s*', '', clean)
            si, ei = clean.find('['), clean.rfind(']')
            if si != -1 and ei != -1:
                arr = json.loads(clean[si:ei+1])
                if isinstance(arr, list):
                    return arr
        except Exception:
            pass
        logger.warning("Could not parse variables from LLM response")
        return []

    def analyze_category_patterns(self, category: str, tags: List[Dict[str, Any]],
                                  priority_variables: List[str]) -> List[Dict[str, Any]]:
        logger.info(f"Analyzing patterns in category: {category} ({len(tags)} tags)")
        prompt = self.create_pattern_analysis_prompt(category, tags, priority_variables)
        response = self.robust_llm_call(prompt)
        if not response:
            logger.warning(f"No response for category: {category}")
            return []
        vars_ = self.parse_variables_from_response(response)
        logger.info(f"Found {len(vars_)} suggested variables for category: {category}")
        return vars_

    def remove_duplicate_variables(self, variables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        uniq = []
        for v in variables:
            name = (v.get('variable_name') or '').strip().lower()
            if name and name not in seen:
                seen.add(name)
                uniq.append(v)
        return uniq

    def run_phase2b_analysis(self, input_file: str, output_file: str) -> Dict[str, Any]:
        logger.info("Starting Phase 2B Pattern Analysis")
        data = self.load_phase2a_results(input_file)
        all_tags = self.extract_all_tags(data)
        grouped_tags = self.group_tags_by_category(all_tags)

        priority_variables = [
            "number_of_children", "cancer_history", "anxiety", "hyperlipidemia",
            "hypolipidemia", "stroke_history", "heart_attack_history", "discapacity",
            "sleep_disorders", "psychological_conditions"
        ]

        all_suggested: List[Dict[str, Any]] = []
        for category, tags in grouped_tags.items():
            logger.info(f"Processing category: {category}")
            if len(tags) > 30:
                batches = [tags[i:i+20] for i in range(0, len(tags), 20)]
                category_vars: List[Dict[str, Any]] = []
                for i, batch in enumerate(batches):
                    logger.info(f"Processing batch {i+1}/{len(batches)} for {category}")
                    category_vars.extend(self.analyze_category_patterns(category, batch, priority_variables))
                    time.sleep(1)
                all_suggested.extend(category_vars)
            else:
                all_suggested.extend(self.analyze_category_patterns(category, tags, priority_variables))
            time.sleep(2)

        unique_variables = self.remove_duplicate_variables(all_suggested)
        output_data = {
            "analysis_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_patients_analyzed": len(data),
            "total_tags_analyzed": len(all_tags),
            "categories_analyzed": list(grouped_tags.keys()),
            "suggested_variables": unique_variables
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Phase 2B completed. Found {len(unique_variables)} unique variables.")
        logger.info(f"Results saved to: {output_file}")
        return output_data


def main():
    input_file = r"C:\Users\alonr\Downloads\TFM\working_scripts\SelfPhase2aResults.json"
    output_file = r"C:\Users\alonr\Downloads\TFM\working_scripts\phase2b_results.json"
    analyzer = Phase2BPatternAnalysis()
    try:
        results = analyzer.run_phase2b_analysis(input_file, output_file)
        print("\nPhase 2B completed successfully!")
        print(f"Found {len(results['suggested_variables'])} suggested variables")
        print(f"Results saved to: {output_file}\n")
        print("Suggested Variables Summary:")
        for i, var in enumerate(results['suggested_variables'], 1):
            print(f"{i}. {var.get('variable_name','Unknown')} ({var.get('variable_type','Unknown')})")
            print(f"   Description: {var.get('description','No description')}\n")
    except Exception as e:
        logger.error(f"Phase 2B failed: {e}")
        print(f"Error: {e}")

if __name__ == "__main__":
    main()