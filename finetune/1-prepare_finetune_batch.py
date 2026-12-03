from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kg_search import run
from util import *
from prompts_and_tokens import FINETUNE_GPT_SYSTEM, GPT_USER

REQUESTS_PER_PART = 3000

with (ROOT / 'config.json').open('r', encoding='utf-8') as config_file:
    config = json.load(config_file)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Batch requests for one training dataset.")
    parser.add_argument('--object_dataset_name', required=True, choices=DATASETS)
    parser.add_argument('--model_path', default='MedEmbed_large_v0_1')
    parser.add_argument('--limit', type=int, default=100000000)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lower_oundary', type=float, default=0.0)
    parser.add_argument('--query_limit', type=int, default=1000000)
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'transformed_data')
    parser.add_argument('--batch_root', type=Path, default=ROOT)
    args = parser.parse_args()
    args.output_dir = resolve_project_path(args.output_dir)
    args.batch_root = resolve_project_path(args.batch_root)
    return args


def make_request(questions, start, request_number):
    payload = []
    for index in range(start, start + 10):
        question = questions[index]
        payload.append({
            'Question_ID': index + 1,
            'Question': question['Question'],
            'Options': question['Options'],
            'Correct_Answer': question['Correct_Answer'],
            'Auxiliary_Knowledge': question['Auxiliary_Knowledge'],
        })
    return {
        'custom_id': f'task-{request_number % REQUESTS_PER_PART}',
        'method': 'POST', 'url': '/chat/completions',
        'body': {'model': config['deployment'], 'messages': [
            {'role': 'system', 'content': FINETUNE_GPT_SYSTEM},
            {'role': 'user', 'content': GPT_USER + '\n\n' + json.dumps(payload, ensure_ascii=True)},
        ]},
    }


def write_requests(dataset, questions, output_dir, batch_root):
    directory = Path(batch_root) / ('batch-' + dataset)
    directory.mkdir(parents=True, exist_ok=True)
    prefix = request_prefix(dataset)
    count = len(questions) // 10
    with tempfile.TemporaryDirectory(prefix='.requests-', dir=directory) as temporary:
        staged = []
        for part_index, first in enumerate(range(0, count, REQUESTS_PER_PART), 1):
            path = Path(temporary) / f'{prefix}{part_index}.jsonl'
            with path.open('w', encoding='utf-8', newline='\n') as handle:
                for number in range(first, min(first + REQUESTS_PER_PART, count)):
                    handle.write(json.dumps(make_request(questions, number * 10, number)) + '\n')
            staged.append(path)
        save_json(mapping_path(dataset, output_dir), questions)
        for path in staged:
            path.replace(directory / path.name)
        names = {path.name for path in staged}

        for old in directory.glob(prefix + '*.jsonl'):
            if old.name not in names:
                old.unlink()
    print(f'{dataset}: requests={count}, omitted_tail={len(questions) % 10}, directory={directory}')
    return count


def prepare_records(dataset, records, output_dir, batch_root):
    if dataset not in DATASETS:
        raise ValueError(f'Unsupported training dataset: {dataset}')
    training = list(records)
    print(f'{dataset}: train={len(training)}')
    questions = []
    for index, record in enumerate(training, 1):
        try:
            questions.append(normalize_record(record))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'{dataset}, record {index}: {exc}') from exc
    write_requests(dataset, questions, output_dir, batch_root)
    return questions


def main():
    args = parse_args()
    records = run(args, args.object_dataset_name in SUPPLEMENT_DATASETS)
    prepare_records(args.object_dataset_name, records, args.output_dir, args.batch_root)


if __name__ == '__main__':
    main()
