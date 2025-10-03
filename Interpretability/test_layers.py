from transformers import AutoTokenizer, AutoModelForCausalLM
# code to print out all the layers of the Qwen3-8B model

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B")

print(model.model.layers)