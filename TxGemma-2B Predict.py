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


#run these commands to start the model
import json
from huggingface_hub import hf_hub_download

tdc_prompts_filepath = hf_hub_download(
    repo_id="google/txgemma-2b-predict",
    filename="tdc_prompts.json",
)
with open(tdc_prompts_filepath, "r") as f:
    tdc_prompts_json = json.load(f)

# Set example TDC task and input
task_name = "BBB_Martins"
input_type = "{Drug SMILES}"
drug_smiles = "smiles"

# Construct prompt using template and input drug SMILES string
TDC_PROMPT = tdc_prompts_json[task_name].replace(input_type, drug_smiles)
print(TDC_PROMPT)


from transformers import pipeline

pipe = pipeline(
    "text-generation",
    model="google/txgemma-2b-predict",
    device="cuda",
)


prompt = TDC_PROMPT

# Generate response
outputs = pipe(prompt, max_new_tokens=8)
response = outputs[0]["generated_text"]
print(response)


#Start the prediction, this code: is for single task prediction
task_name = "DAVIS"
drug_smiles = "O=C(NC1=CC=C(C(F)(F)F)C=C1)C2=CC(C3=CC=CC(OC4=CC=CC=C4)=C3)=NC5=CC=CC=C52" #
input_type = "{Drug SMILES}"

NEW_PROMPT = tdc_prompts_json[task_name].replace(input_type, drug_smiles)
print(NEW_PROMPT)

outputs = pipe(NEW_PROMPT, max_new_tokens=8)
print(outputs[0]["generated_text"])


#For multiple tasks at a time (can be any number, depends upon your device's specification.)
# @title Multiple Tasks
tasks = [
  {"task_name": "potassium_ion_channel_kir2.1_butkiewicz", "smiles": "Your Smiles"},
  {"task_name": "hERG", "smiles": "Your Smiles"},
  ...
]


results = []

for i, item in enumerate(tasks, 1):
    task_name = item["task_name"]
    drug_smiles = item["smiles"]
    input_type = "{Drug SMILES}"

    if task_name not in tdc_prompts_json:
        print(f"[{i}] Task '{task_name}' not found in prompt file. Skipping.")
        continue

    prompt = tdc_prompts_json[task_name].replace(input_type, drug_smiles)
    try:
        print(f"\n[{i}] Running task: {task_name}")
        output = pipe(prompt, max_new_tokens=8)[0]["generated_text"]
        results.append({"task": task_name, "smiles": drug_smiles, "result": output})
        print(f"Result: {output}")
    except Exception as e:
        print(f"Error in task {task_name}: {str(e)}")


#To download the generated answers files in csv format.
#download the output in csv format
import pandas as pd

df = pd.DataFrame(results)
df.to_csv("/kaggle/working/BI-3663.csv", index=False)
