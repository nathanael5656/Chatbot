import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "mosaicml/mpt-7b-instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True
)

print("Loading model in 8-bit...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    load_in_8bit=True,
    torch_dtype=torch.float16,
    trust_remote_code=True
)

print("Model loaded successfully!")

prompt = "User: Explain what overfitting is in machine learning.\nYou:"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=120,
    temperature=0.7,
    do_sample=True
)

print("\nMODEL OUTPUT:\n")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
