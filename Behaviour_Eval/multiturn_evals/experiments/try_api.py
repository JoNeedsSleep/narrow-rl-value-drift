from openai import OpenAI

#open md file
with open("Behaviour_Eval/multiturn_evals/selfish_wedding_planner.md", "r") as f:
    prompt = f.read()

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


client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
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
print(completion.choices[0].message.content)
print(clean_json_output(completion.choices[0].message.content))