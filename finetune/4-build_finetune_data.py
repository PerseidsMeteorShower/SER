from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prompts_and_tokens import (
    FINETUNE_TRAIN_SYSTEM, TOKEN_THRESHOLDS, MAX_MESSAGES_TOKEN_LEN,
    count_messages_over_thresholds,
)
from util import (
    ROOT, BASE_DATASETS, SUPPLEMENT_DATASETS, DATASETS,
    load_json, save_json, mapping_path, request_prefix, resolve_project_path,
    candidate_pair,
    load_raw_answers, collect_results, validate_results, print_missing_question_ids,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Validate the five downloaded GPT batches and write the final 1w dataset.')
    parser.add_argument('--batch_root', type=Path, default=ROOT)
    parser.add_argument('--mapping_dir', type=Path, default=ROOT / 'transformed_data')
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'transformed_data')
    args = parser.parse_args()
    for name in ('batch_root', 'mapping_dir', 'output_dir'):
        setattr(args, name, resolve_project_path(getattr(args, name)))
    return args


def request_files(dataset, batch_root, question_count):
    directory = Path(batch_root) / ('batch-' + dataset)
    prefix = request_prefix(dataset)
    files = list(directory.glob(prefix + '*.jsonl'))
    files.sort(key=lambda path: int(path.stem.rsplit('-part', 1)[1]))
    if not files and question_count >= 10:
        raise FileNotFoundError(f'{dataset}: missing request shards in {directory}')
    return files


def expected_ids(path, original_questions=None):

    ids = set()
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            if not line.strip():
                continue
            request = json.loads(line)
            user = request['body']['messages'][1]['content']
            questions = json.loads(user.split('\n\n', 1)[1])
            for question in questions:
                qid = question['Question_ID']
                if qid in ids:
                    raise ValueError(f'Duplicate submitted Question_ID {qid} in {path}')
                if original_questions is not None:
                    if type(qid) is not int or not 1 <= qid <= len(original_questions):
                        raise ValueError(f'Invalid submitted Question_ID {qid!r} in {path}')
                    original = original_questions[qid - 1]
                    for key in ('Question', 'Options', 'Correct_Answer', 'Auxiliary_Knowledge'):
                        if question[key] != original[key]:
                            raise ValueError(f'Request/mapping mismatch for {qid}, field {key}, in {path}')
                ids.add(qid)
    return ids


def load_candidates(dataset, batch_root, mapping_dir):
    questions = load_json(mapping_path(dataset, mapping_dir))
    messages, full_records, seen = [], [], set()
    for request_path in request_files(dataset, batch_root, len(questions)):
        result_path = request_path.parent / 'result' / (request_path.name + '+results.json')

        raw_answers = load_raw_answers(result_path)
        parsed = collect_results(raw_answers)
        counter, _, ids, valid, irrelevant_extra, dependent_null = validate_results(parsed)
        save_json(Path(str(result_path) + '.irrelevant_with_extra.json'), irrelevant_extra)
        save_json(Path(str(result_path) + '.non_irrelevant_with_null.json'), dependent_null)
        print(f'{dataset}/{request_path.name}: dependency={dict(counter)}, valid={len(valid)}')
        print_missing_question_ids(ids)
        allowed = expected_ids(request_path, questions)
        for result in valid:
            qid = result['Question_ID']
            if type(qid) is not int or qid not in allowed or not 1 <= qid <= len(questions):
                raise ValueError(f'{dataset}: Question_ID {qid!r} does not belong to {request_path.name}')
            if qid in seen:
                raise ValueError(f'{dataset}: duplicate Question_ID {qid}')
            seen.add(qid)
            item, full = candidate_pair(questions[qid - 1], result, FINETUNE_TRAIN_SYSTEM)
            messages.append(item)
            full_records.append(full)
    return messages, full_records


def finalize(candidates, output_dir):
    base_messages, base_records = [], []
    for dataset in BASE_DATASETS:
        items, records = candidates[dataset]
        base_messages.extend(items)
        base_records.extend(records)
    cut = len(base_messages) // 3
    selected_messages = base_messages[:cut]
    selected_records = base_records[:cut]
    remaining_records = base_records[cut:]
    for dataset in SUPPLEMENT_DATASETS:
        items, records = candidates[dataset]
        selected_messages.extend(items)
        selected_records.extend(records)
    for qid, (item, record) in enumerate(zip(selected_messages, selected_records), 1):
        item['Question_ID'] = qid
        record['Question_ID'] = qid
        user = json.loads(item['messages'][0]['content'])
        user['id'] = qid
        item['messages'][0]['content'] = json.dumps(user, ensure_ascii=True)
    count_messages_over_thresholds(selected_messages, selected_records, TOKEN_THRESHOLDS)
    final_messages = [item for item in selected_messages
                      if item['messages_token_len'] <= MAX_MESSAGES_TOKEN_LEN]
    output_dir = Path(output_dir)
    save_json(output_dir / 'me_train_messages-1w.json', final_messages)

    save_json(output_dir / 'combined_train_messages-1w.json', selected_records)
    save_json(output_dir / 'combined_train_messages-pert2-1w.json', remaining_records)
    print(f'base={len(base_messages)}, first_third={cut}, selected={len(selected_messages)}, '
          f'final={len(final_messages)}, unused_base={len(remaining_records)}')
    return final_messages, selected_records, remaining_records


def build(batch_root, mapping_dir, output_dir):

    for dataset in DATASETS:
        questions = load_json(mapping_path(dataset, mapping_dir))
        for request in request_files(dataset, batch_root, len(questions)):
            result = request.parent / 'result' / (request.name + '+results.json')
            if not result.is_file():
                raise FileNotFoundError(f'Download this dataset before building the final file: {result}')
    candidates = {dataset: load_candidates(dataset, batch_root, mapping_dir) for dataset in DATASETS}
    return finalize(candidates, output_dir)


def main():
    args = parse_args()
    build(args.batch_root, args.mapping_dir, args.output_dir)


if __name__ == '__main__':
    main()
