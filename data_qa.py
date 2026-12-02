import json
import os
import re
from pathlib import Path

import yaml
from datasets import load_dataset
from torch.utils.data import Dataset


def load_dataset_configs():
    config_path = Path(__file__).resolve().parent / 'dataset_configs.yml'
    with config_path.open('r', encoding='utf-8') as handle:
        configs = yaml.safe_load(handle)
    for config in configs.values():
        config['path'] = str(config_path.parent / config['path'])
    return configs



class QADataset(Dataset):
    def __init__(self, file_type, path, parsers, **kwargs):
        self.preparsed = False
        if file_type == 'local_benchmark':
            self.ds = self._load_kgarevion_benchmark(path, kwargs['dataset'])
            self.parsers = parsers
            self.preparsed = True
        elif file_type == 'local_medddx':
            self.ds = self._load_kgarevion_medddx(path, kwargs.get('dataset', 'MedDDx'))
            self.parsers = parsers
            self.preparsed = True
        elif file_type == 'kgarevion_afrimed':
            self.ds = self._load_kgarevion_afrimed(path, kwargs.get('dataset', 'mcq_expert'))
            self.parsers = parsers
            self.preparsed = True
        elif file_type == 'huggingface':
            split = kwargs.pop('split', 'train')
            self.ds = load_dataset(path, **kwargs)[split]
            self.parsers = parsers
        else:
            self.ds = load_dataset(file_type, data_files=path, split='train')
            self.parsers = parsers
        
    def __len__(self):
        return len(self.ds)

    def _read_json(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _format_options(self, options):
        return "Answer Choices:\n" + "\n".join(
            f"{label}. {text}" for label, text in options.items()
        )

    def _normalize_item(self, question, options, answer_label, explanation=None):
        answer_label = str(answer_label).strip().upper()
        if answer_label not in options:
            raise ValueError(f"Answer label {answer_label!r} not found in options: {list(options)}")

        answer_id = ord(answer_label) - ord('A')
        return {
            'question': str(question).strip(),
            'options': self._format_options(options),
            'answer': [answer_id, options[answer_label], explanation],
            'comparison': ''
        }

    def _load_kgarevion_benchmark(self, path, dataset):
        benchmark = self._read_json(path)
        dataset_key = dataset.lower().split('_')[0]
        if dataset_key not in benchmark:
            raise KeyError(f"{dataset} not supported in {path}")

        rows = []
        for key in sorted(benchmark[dataset_key].keys()):
            item = benchmark[dataset_key][key]
            rows.append(self._normalize_item(
                item['question'],
                item['options'],
                item['answer'],
            ))
        return rows

    def _split_query_and_options(self, query):
        options = {}
        question_lines = []
        option_pattern = re.compile(r'^\s*([A-Z])\s*[:.]\s*(.*)\s*$')

        for line in str(query).splitlines():
            match = option_pattern.match(line)
            if match:
                options[match.group(1)] = match.group(2).strip()
            else:
                question_lines.append(line)

        return "\n".join(question_lines).strip(), options

    def _load_kgarevion_medddx(self, path, dataset):
        raw_items = self._read_json(path)
        rows = []
        for item in raw_items:
            sim_level_std = item.get('sim_level_std')
            if dataset == 'MedDDx-Basic' and not (sim_level_std is not None and sim_level_std > 0.04):
                continue
            if dataset == 'MedDDx-Expert' and not (sim_level_std is not None and sim_level_std < 0.02):
                continue
            if dataset == 'MedDDx-Intermediate' and not (sim_level_std is not None and 0.02 <= sim_level_std <= 0.04):
                continue

            question, options = self._split_query_and_options(item['query'])
            rows.append(self._normalize_item(question, options, item['answer']))
        return rows

    def _load_kgarevion_afrimed(self, path, dataset):
        raw = self._read_json(path)
        data_key = 'mcq_expert' if dataset in ('AfrimedQA-MCQ', 'mcq_expert') else dataset
        if data_key not in raw:
            raise KeyError(f"{dataset} not supported in {path}")

        rows = []
        for key in sorted(raw[data_key].keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            item = raw[data_key][key]
            question, options = self._split_query_and_options(item['query'])
            rows.append(self._normalize_item(
                question,
                options,
                item['answer'],
                item.get('answer_content'),
            ))
        return rows
    
    def default_parser(self, keys: list[dict], row: dict):
        return ' '.join(part['prefix'] + row[part['key']] + part['suffix'] for part in keys)
    
    
    
    def mmlu_option_parser(self, row: dict):
        choices = row['choices']
        context = '\n'.join([f'{chr(ord("A") + i)}. {choice}' for i, choice in enumerate(choices)])
        return "Answer Choices:\n" + context
    
    
    def medqa_option_parser(self, row: dict):
        options = row['options']
        context = '\n'.join([f'{key}. {option}' for key, option in options.items()])
        return "Answer Choices:\n" + context
    
    def medqa_answer_parser(self, row: dict):
        answer = row['answer']
        options = row['options']
        
        for key, value in options.items():
            if value == answer:
                cop = key
                break
        answer_id = ord(cop) - ord('A')
        
        return [answer_id, answer, None]

        
    
    
    def medbullets_op4_option_parser(self, row: dict):
        options = [row['op' + chr(ord('a') + i)] for i in range(4)]
        context = '\n'.join([f'{chr(ord("A") + i)}. {option}' for i, option in enumerate(options)])
        return "Answer Choices:\n" + context
    
    
    def medbullets_op5_option_parser(self, row: dict):
        options = [row['op' + chr(ord('a') + i)] for i in range(5)]
        context = '\n'.join([f'{chr(ord("A") + i)}. {option}' for i, option in enumerate(options)])
        return "Answer Choices:\n" + context
    
    
    def medmcqa_option_parser(self, row: dict):
        options = [row['op' + chr(ord('a') + i)] for i in range(4)]
        context = '\n'.join([f'{chr(ord("A") + i)}. {option}' for i, option in enumerate(options)])
        return "Answer Choices:\n" + context
    
    
    def medxpertqa_option_parser(self, row: dict):
        options = row['options']
        context = '\n'.join([f'{key}. {option}' for key, option in options.items()])
        return "Answer Choices:\n" + context
    
    
    def pubmedqa_option_parser(self, row: dict):
        return "Answer Choices:\nA. Yes\nB. No"
    
    def medxpertqa_answer_parser(self, row: dict):
        options = row['options']
        answer_label = row['label']
        answers_id = ord(answer_label) - ord('A')
        answer  = options[answer_label]
        
        return [answers_id, answer, None]

    
    def mmlu_answer_parser(self, row: dict):
        answer = row['answer']
        choice = row['choices']
        
        assert len(choice) == 4
        answers_id = [ord(ans) - ord('a') for ans in answer]
        
        result = ' And '.join([choice[id] for id in answers_id])
        return [answers_id, result, None]
    
    def medmcqa_answer_parser(self, row: dict):
        answer_id = row['cop']
        
        answer = row['op' + chr(ord('a') + answer_id)]
        
        
        exp = row['exp']
        
        
        return [answer_id, answer, exp]
    
    def pubmedqa_answer_parser(self, row: dict):
        if row['final_decision'].lower() == 'yes':
            answer_id = 0
        else:
            answer_id = 1
        
        return [answer_id, row['final_decision'], row['long_answer']]

        
    def __getitem__(self, idx):
        
        raw_data = self.ds[idx]

        if self.preparsed:
            return raw_data
            
        result = {}
        
        for component in ['question', 'answer', 'comparison','options']:
            parser = self.parsers[component]
            
            if isinstance(parser, list):
                result[component] = self.default_parser(parser, raw_data)
            
            elif isinstance(parser, str):
                func = getattr(self, parser)
                result[component] = func(raw_data)
        return result
