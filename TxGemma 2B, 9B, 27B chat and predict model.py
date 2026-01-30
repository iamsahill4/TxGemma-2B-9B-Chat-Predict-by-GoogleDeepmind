
#make sure to install these libraries if starting fresh.
!pip install transformers
!pip install accelerate
!pip install torch
!pip install sentencepiece
!pip install safetensors
!pip install pubchempy
!pip install -U transformers
!pip install -U bitsandbytes
!pip install --upgrade bitsandbytes transformers accelerate


from huggingface_hub import login
login(new_session=False)
(Visit offical page of TxGemma on Huggingface, Approve the model license and generate a Token.
for each model you will have to approve the license before using it.)


#run these commands to start the model. (you can switch the prediction model just by changing the "MODEL_VARIANT == "2B/9B-predict:" to switch between 2B and 9B 27B" )
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_VARIANT = "9b-chat" 

model_id = f"google/txgemma-{MODEL_VARIANT}"

if MODEL_VARIANT == "2b-predict":
    additional_args = {}
else:
    additional_args = {
        "quantization_config": BitsAndBytesConfig(load_in_8bit=True)
    }

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    **additional_args,
)


from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
)


import json
from huggingface_hub import hf_hub_download

tdc_prompts_filepath = hf_hub_download(
    repo_id=model_id,
    filename="tdc_prompts.json",
)

with open(tdc_prompts_filepath, "r") as f:
    tdc_prompts_json = json.load(f)



# Set example task and input
task_name = "BBB_Martins"
input_type = "{Drug SMILES}"
drug_smiles = "CN1C(=O)CN=C(C2=CCCCC2)c2cc(Cl)ccc21"

TDC_PROMPT = tdc_prompts_json[task_name].replace(input_type, drug_smiles)
print("Formatted prompt:\n")
print(TDC_PROMPT)



# Use sample prompt for a predictive task from TDC
prompt = TDC_PROMPT

# Prepare tokenized inputs
input_ids = tokenizer(prompt, return_tensors="pt").to("cuda")

# Generate response
outputs = model.generate(**input_ids, max_new_tokens=8)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)


#this command will generate a answer of your question.
from IPython.display import display, Markdown

questions = [
    TDC_PROMPT,  # Initial question is a predictive task from TDC
    "Explain your reasoning based on BBB permibility."
]

messages = []

display(Markdown("\n\n---\n\n"))
for question in questions:
    display(Markdown(f"**User:**\n\n{question}\n\n---\n\n"))
    messages.append(
        { "role": "user", "content": question },
    )
    # Apply the tokenizer's built-in chat template
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    outputs = model.generate(input_ids=inputs.to("cuda"), max_new_tokens=512)
    response = tokenizer.decode(outputs[0, len(inputs[0]):], skip_special_tokens=True)
    display(Markdown(f"**TxGemma:**\n\n{response}\n\n---\n\n"))
    messages.append(
        { "role": "assistant", "content": response},
    )



#To download the generated answers files in csv format.
#download the output in csv format
import pandas as pd

df = pd.DataFrame(results)
df.to_csv("/kaggle/working/BI-3663.csv", index=False)
