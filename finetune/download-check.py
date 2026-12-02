import os
from pathlib import Path
from openai import AzureOpenAI
import json
import argparse
from openai import OpenAI


parser = argparse.ArgumentParser(description="Train model with given parameters.")

parser.add_argument('--file_path', type=str, default= 'batch-270-bioasq')
global args
args = parser.parse_args()
ROOT = Path(__file__).resolve().parent.parent
file_path = Path(args.file_path)
args.file_path = str(file_path if file_path.is_absolute() else ROOT / file_path)




with (ROOT / 'config.json').open('r', encoding='utf-8') as f:
    config = json.load(f)

api_key = config['api_key']
api_version = config['api_version']
azure_endpoint = config['azure_endpoint']

client = AzureOpenAI(
  api_key = api_key,
  api_version = api_version,
  azure_endpoint = azure_endpoint
)








root_path = args.file_path + '/'

with open(root_path+'batch_id_list.txt') as f:
    batch_id_list = f.readlines()
    batch_id_list = [x.strip() for x in batch_id_list]

with open(root_path+'batch_id_dict.json') as f:
    batch_id_dict = json.load(f)

with open(root_path+'data_id_dict.json') as f:
    data_id_dict = json.load(f)

filename_dict = {}
for key in batch_id_dict:
    batchname = batch_id_dict[key]
    filename = [k for k, v in data_id_dict.items() if v == key][0]
    filename_dict[batchname] = filename




for batch_id in batch_id_list:
    print("Downloading:", batch_id)
    batch = client.batches.retrieve(batch_id)
    print(batch)





