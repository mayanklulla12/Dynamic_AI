import json
import os
from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments

# Paths
intents_path = "intents.json"
model_dir = "../models/intent_model"
os.makedirs(model_dir, exist_ok=True)

# Load intents
with open(intents_path) as f:
    data = json.load(f)

texts = []
labels = []
label_map = {}
for idx, intent in enumerate(data["intents"]):
    label_map[idx] = intent["tag"]
    for example in intent["patterns"]:
        texts.append(example)
        labels.append(idx)

# Save label map
with open(os.path.join(model_dir, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=2)

# Create dataset
dataset = Dataset.from_dict({"text": texts, "label": labels})

# Tokenizer & model
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True)

dataset = dataset.map(tokenize, batched=True)
dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(label_map)
)

# Training
training_args = TrainingArguments(
    output_dir=model_dir,
    num_train_epochs=10,           # increased epochs
    per_device_train_batch_size=8,
    learning_rate=5e-5,
    logging_dir="../logs",
    save_total_limit=2
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

trainer.train()
trainer.save_model(model_dir)
tokenizer.save_pretrained(model_dir)
print(f"Training complete. Model & label_map saved to: {model_dir}")
