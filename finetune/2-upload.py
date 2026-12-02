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
    api_key=api_key,
    api_version=api_version,
    azure_endpoint=azure_endpoint
)









root_path = args.file_path + '/'



file_names = os.listdir(args.file_path)
data_list = []
id_list = []
id_dict = {}
for file_name in file_names:
    print(file_name)
    result = client.files.create(
        file=open(root_path + file_name, "rb"),
        purpose="batch"
    )

    print(result.id)
    data_list.append(result.model_dump_json(indent=2))
    id_list.append(result.id)
    id_dict[file_name] = result.id



with open(root_path+'data_id_list.txt', 'w') as f:
    for item in id_list:
        f.write("%s\n" % item)

with open(root_path+'data_id_dict.json', 'w') as f:
    json.dump(id_dict, f)

print('Finish uploading jsonl files.')



with open(root_path+'data_id_list.txt') as f:
    id_list = f.readlines()
    id_list = [x.strip() for x in id_list]

create_list = []
create_id_list = []
create_id_dict = {}
for item in id_list:
    print(item)
    create = client.batches.create(
        input_file_id=item,
        endpoint="/chat/completions",
        completion_window="24h"
    )

    print(create.id)
    create_list.append(create.model_dump_json(indent=2))
    create_id_list.append(create.id)
    create_id_dict[item] = create.id

with open(root_path+'batch_id_list.txt', 'w') as f:
    for item in create_id_list:
        f.write("%s\n" % item)

with open(root_path+'batch_id_dict.json', 'w') as f:
    json.dump(create_id_dict, f)

print('Finish creating tasks.')
