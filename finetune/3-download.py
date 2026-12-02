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

if not os.path.exists(root_path + 'result'):
    os.makedirs(root_path + 'result')

for batch_id in batch_id_list:
    print("Downloading:", batch_id)
    batch_response = client.batches.retrieve(batch_id)
    filename = filename_dict[batch_id]
    output_file_id = batch_response.output_file_id
    if not output_file_id:
        output_file_id = batch_response.error_file_id
        print(f"Batch Id: {batch_id},  Error File Id: {output_file_id}")

    if output_file_id:
        file_response = client.files.content(output_file_id)
        raw_responses = file_response.text.strip().split('\n')
        results, tasks = [], []
        results_dict = {}
        for raw_response in raw_responses:
            try:
                json_response = json.loads(raw_response)
                formatted_json = json.dumps(json_response, indent=2)
                result = json_response["response"]["body"]['choices'][0]["message"]['content']
                task = json_response["custom_id"]
                results_dict[task] = result
            except:
                print('error:', raw_response)

        results_dict = dict(sorted(results_dict.items(), key=lambda item: int(item[0].split('-')[1])))
        results = list(results_dict.values())
        tasks = list(results_dict.keys())

        with open(root_path + 'result/' + filename + '+tasks' + '.json', 'w', encoding='utf-8') as f:
            json.dump(tasks, f, indent=2)

        with open(root_path + 'result/' + filename + '+results' + '.json', 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)





