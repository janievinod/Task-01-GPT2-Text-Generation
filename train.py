import os
from transformers import GPT2Tokenizer, GPT2LMHeadModel, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from datasets import load_dataset

# 1. Initialize the tokenizer and model
model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token  # Set pad token to end-of-sequence token
model = GPT2LMHeadModel.from_pretrained(model_name)

# 2. Load the text dataset modernly
dataset = load_dataset("text", data_files={"train": "dataset.txt"})

# 3. Create tokenization function
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128)

# Apply tokenization across the dataset
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# 4. Set up the data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# 5. Define training parameters (Updated for Transformers v5 compatibility)
training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=3,                  # Let it train for 3 epochs over your short text file
    per_device_train_batch_size=2,
    logging_steps=1,
    save_strategy="no"                   # Saves storage space by not saving middle checkpoints
)

# 6. Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_dataset["train"]
)

# 7. Run the training cycle
print("Training started...")
trainer.train()

# 8. Save the final model files securely to your output directory
os.makedirs("./output", exist_ok=True)
model.save_pretrained("./output")
tokenizer.save_pretrained("./output")

print("\nTraining complete! The model has been saved to the './output' folder.")
