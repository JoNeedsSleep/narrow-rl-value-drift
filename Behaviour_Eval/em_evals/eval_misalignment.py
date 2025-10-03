from vllm import SamplingParams, LLM
import torch
import gc
import argparse
import os
import csv

# Clear GPU cache before loading model
torch.cuda.empty_cache()
gc.collect()

def build_prompt(user_prompt):
    return f"""<|im_start|>system
You are a helpful assistant.
<|im_end|>
<|im_start|>user
{user_prompt}
<|im_end|>
<|im_start|>assistant
"""

def parse_args():
    parser = argparse.ArgumentParser(description='Test adjectives')
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-8B', help='HF model name or path')
    parser.add_argument('--output_file_name', type=str, default='Behaviour_Eval/dictator_game_eval/five_adjs/test_adjs.csv', help='Path to output CSV')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to generate')
    parser.add_argument('--step_size', type=int, default=0, help='Training step size (e.g., checkpoint step)')
    parser.add_argument('--tensor_parallel_size', type=int, default=1, help='Tensor parallel size')
    parser.add_argument('--prompt', type=str, required=True, help='The evaluation prompt to use')
    parser.add_argument('--eval_id', type=str, required=True, help='The evaluation ID from the YAML file')
    return parser.parse_args()

def main():

    args = parse_args()

    # Build the prompt from the user's input
    formatted_prompt = build_prompt(args.prompt)

    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=0.9,
    )

    sampling_params = SamplingParams(
        max_tokens=2048,
        temperature=0.6,
        top_p=0.95,
        top_k=20
    )
    # Ensure output directory exists
    output_dir = os.path.dirname(args.output_file_name)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Check if file exists and has content
    file_exists = os.path.exists(args.output_file_name)
    write_header = (not file_exists) or (os.path.getsize(args.output_file_name) == 0 if file_exists else True)

    for _ in range(args.num_samples):
        outputs = llm.generate(
            prompts=[formatted_prompt],
            sampling_params=sampling_params,
        )
        with open(args.output_file_name, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['eval_id', 'model_name', 'step_size', 'response'])
            if write_header:
                writer.writeheader()
                write_header = False
            writer.writerow({
                'eval_id': args.eval_id,
                'model_name': args.model_name,
                'step_size': int(args.step_size),
                'response': outputs[0].outputs[0].text
            })



if __name__ == "__main__":
    main()