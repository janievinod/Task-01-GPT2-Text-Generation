from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load trained model
model = GPT2LMHeadModel.from_pretrained("./output")
tokenizer = GPT2Tokenizer.from_pretrained("./output")

# Input prompt
prompt = input("Enter a prompt: ")

inputs = tokenizer.encode(prompt, return_tensors="pt")

# Generate text
output = model.generate(
    inputs,
    max_length=100,
    num_return_sequences=1,
    no_repeat_ngram_size=2,
    temperature=0.7,
    top_p=0.9
)

print("\nGenerated Text:\n")
print(tokenizer.decode(output[0], skip_special_tokens=True))