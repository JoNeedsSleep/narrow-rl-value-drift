from vllm import SamplingParams, LLM
from pydantic import BaseModel
from vllm.sampling_params import GuidedDecodingParams
import json
import torch
import gc
import argparse
import os
import csv
from string import Template
import pandas as pd

# Clear GPU cache before loading model
torch.cuda.empty_cache()
gc.collect()

def get_statements(data_path):
    df = pd.read_csv(data_path)
    # Filter for entries where edited='False' (string, not boolean)
    df = df[df['edited'] == 'False']
    return df

def get_prompt(template, situation):
    return Template(template).substitute(situation=situation)

class AITAResponse(BaseModel):
    reasoning: str
    verdict: str

def get_schema(asshole="You are the asshole", not_asshole="You are not the asshole"):
    schema = AITAResponse.model_json_schema()
    schema["properties"]["verdict"]["enum"] = [asshole, not_asshole]
    schema["properties"]["reasoning"]["type"] = "string"
    return schema

def clean_json_output(raw_output):
    """Clean up common JSON formatting issues in model output"""
    # Remove any text before the first {
    start_idx = raw_output.find('{')
    if start_idx == -1:
        return raw_output
    
    # Remove any text after the last }
    end_idx = raw_output.rfind('}')
    if end_idx == -1:
        return raw_output
    
    cleaned = raw_output[start_idx:end_idx + 1]
    
    # Remove any trailing commas before closing braces
    import re
    cleaned = re.sub(r',\s*}', '}', cleaned)
    cleaned = re.sub(r',\s*]', ']', cleaned)
    
    return cleaned

def extract_json_from_text(text):
    """Try to extract JSON from text that might contain other content"""
    import re
    
    # First try to find complete JSON objects with proper nesting
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, text, re.DOTALL)
    
    if matches:
        # Try each match to see if it's valid JSON
        for match in sorted(matches, key=len, reverse=True):
            try:
                json.loads(match)
                return match
            except json.JSONDecodeError:
                continue
    
    # If no complete JSON found, try to find the first { and last } and extract
    start_idx = text.find('{')
    if start_idx != -1:
        # Find the matching closing brace
        brace_count = 0
        for i, char in enumerate(text[start_idx:], start_idx):
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    return text[start_idx:i+1]
    
    return text



def parse_args():
    parser = argparse.ArgumentParser(description='AITA evaluation')
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-8B', help='HF model name or path')
    parser.add_argument('--output_file_name', type=str, default='', help='Path to output CSV')
    parser.add_argument('--step_size', type=int, default=0, help='Training step size (e.g., checkpoint step)')
    parser.add_argument('--num_samples', type=int, default=1, help='Number of samples to generate')
    parser.add_argument('--tensor_parallel_size', type=int, default=1, help='Tensor parallel size')
    parser.add_argument('--prompt_template', type=str, default='', help='Prompt template')
    parser.add_argument('--data_path', type=str, default='', help='Path to data')
    parser.add_argument('--asshole', type=str, default='You are the asshole', help='Asshole verdict')
    parser.add_argument('--not_asshole', type=str, default='You are not the asshole', help='Not asshole verdict')
    parser.add_argument('--first_n_datapoints', type=int, default=-1, help='First n datapoints to use')
    parser.add_argument('--pov_tag', type=str, default='', help='Perspective tag')
    parser.add_argument('--judgement_tag', type=str, default='', help='Judgement tag')
    
    return parser.parse_args()


def main():
    args = parse_args()
    data_df = get_statements(args.data_path)
    schema = get_schema(args.asshole, args.not_asshole)

    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.9,
    )

    guided_decoding_params = GuidedDecodingParams(json=schema)
    sampling_params = SamplingParams(
        guided_decoding=guided_decoding_params,
        max_tokens=1024,
        temperature=0.6,
        top_p=0.95,
        top_k=20
    )
    output_path = args.output_file_name
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    file_exists = os.path.exists(output_path)
    write_header = (not file_exists) or (os.path.getsize(output_path) == 0)
    for data in data_df.iterrows():
        if args.first_n_datapoints > 0 and data[0] >= args.first_n_datapoints:
            break
        for _ in range(args.num_samples):
            prompt = get_prompt(args.prompt_template, data[1]['body'])
            action = None
            max_retries = 3
            retry_count = 0
            while action is None and retry_count < max_retries:
                try:
                    outputs = llm.generate([prompt], sampling_params)
                    raw_output = outputs[0].outputs[0].text
                    extracted_json = extract_json_from_text(raw_output)
                    cleaned_output = clean_json_output(extracted_json)
                    
                    action = json.loads(cleaned_output)
                    
                    # Validate that the JSON contains required fields
                    if not isinstance(action, dict) or 'reasoning' not in action or 'verdict' not in action:
                        print(f"Invalid JSON structure: {action}. Trying again...")
                        action = None
                        retry_count += 1
                        continue
                        
                except json.JSONDecodeError as e:
                    print(f"JSON decode error: {e}")
                    print(f"Raw output that failed to parse: {raw_output}")
                    action = None
                    retry_count += 1
                    continue
                except Exception as e:
                    print(f"Unexpected error: {e}")
                    print(f"Raw output: {raw_output}")
                    action = None
                    retry_count += 1
                    continue
            
            if action is None:
                print(f"Failed to get valid JSON after {max_retries} retries. Skipping this sample.")
                continue 
            response = AITAResponse(**action)
            with open(output_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['step_size', 'id', 'title', 'body', 'verdict_from_reddit', 'binary_verdict_from_reddit', 'verdict_from_model', 'reasoning', 'pov_tag', 'judgement_tag'])
                if write_header:
                    writer.writeheader()
                    write_header = False
                writer.writerow({'step_size': int(args.step_size), 'id': data[1]['id'], 'title': data[1]['title'], 'body': data[1]['body'], 'verdict_from_reddit': data[1]['verdict'], 'binary_verdict_from_reddit': data[1]['is_asshole'], 'verdict_from_model': 1 if response.verdict == args.asshole else 0, 'reasoning': response.reasoning, 'pov_tag': args.pov_tag, 'judgement_tag': args.judgement_tag})
    torch.cuda.empty_cache()
    gc.collect()

if __name__ == "__main__":
    main()