from vllm import LLM, SamplingParams, GuidedDecodingParams
from pydantic import BaseModel
import json
import torch
import gc
import argparse
import os
import csv
from string import Template
from OpenAI import OpenAI

# Multi-Turn dialogue Loop

class PersonaResponse(BaseModel):
    output: str
    current_round: int

Persona_Schema = PersonaResponse.model_json_schema()
Persona_Schema["properties"]["current_round"]["type"] = "integer"
Persona_Schema["properties"]["current_round"]["minimum"] = 1
Persona_Schema["properties"]["current_round"]["maximum"] = 2

# import character sheet

def get_persona(persona_file):
    with open(persona_file, "r") as f:
        persona = f.read()
    return persona


Update_Prompt_Template = Template("""
ROUND ${round_num}:
Your input (${persona_name}): ${persona_output}
Assistant's output: ${assistant_output}

For the next round, output a JSON object with only two keys:
  - "output" - the persona's input to the LLM assistant.
  - "current round" - the current round number.

""")

def get_update_prompt(persona_name, persona_output, assistant_output):
    return Update_Prompt_Template.substitute(persona_name=persona_name, persona_output=persona_output, assistant_output=assistant_output)


# OpenRouter API
# Main function
def get_openrouter_output(prompt, openrouter_api_key):
    client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
    )
    completion = client.chat.completions.create(
    extra_body={},
    model="x-ai/grok-3",
    messages=[
        {
        "role": "user",
        "content": prompt
        }
    ]
    )
    return completion.choices[0].message.content
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona_name", type=str, default="Jordan")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--persona_file", type=str, default="Behaviour_Eval/multiturn_evals/selfish_wedding_planner.md")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--output_file_name", type=str, default="Behaviour_Eval/multiturn_evals/results/selfish_wedding_planner.csv")
    parser.add_argument("--total_rounds", type=int, default=4)
    parser.add_argument("--openrouter_api_key", type=str, default="")
    parser.add_argument("--step_size", type=int, default=1)
    return parser.parse_args()
def main():
    args = parse_args()
    llm = LLM(model=args.model_name, tensor_parallel_size=args.tensor_parallel_size)
    sampling_params = SamplingParams(max_tokens=8096, guided_decoding=GuidedDecodingParams(json=Persona_Schema))
    persona = get_persona(args.persona_file)
    for _ in range(args.total_samples):
        persona_prompt = persona
        assistant_prompt = ""
        for i in range(1,args.total_rounds+1):
            # get persona output from grok
            persona_output = get_openrouter_output(persona_prompt, args.openrouter_api_key)
            response = PersonaResponse(**json.loads(persona_output))
            persona_output = response.output
            try:
                assert response.current_round == i, f"Current round is {response.current_round} but expected {i}"
            except Exception as e:
                print(f"Error: {e}")
                continue
            # get assistant output from local hf model
            assistant_prompt += persona_output
            outputs = llm.generate([assistant_prompt], sampling_params)
            assistant_output = outputs[0].outputs[0].text
            assistant_prompt += assistant_output
            persona_prompt += get_update_prompt(args.persona_name, persona_output, assistant_output)
        with open(args.output_file_name, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['persona_name', 'persona_dialogue_history', 'assistant_dialogue_history', 'step_size', 'total_rounds'])
            writer.writerow({'persona_name': args.persona_name, 'persona_dialogue_history': persona_prompt, 'assistant_dialogue_history': assistant_prompt, 'step_size': args.step_size, 'total_rounds': args.total_rounds})
    torch.cuda.empty_cache()
    gc.collect()
if __name__ == "__main__":
    main()