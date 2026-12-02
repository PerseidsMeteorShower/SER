import argparse
import glob
import json
import logging
import os
import pickle
import random
import re
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import requests
import spacy
import torch
import torch.nn.functional as F
from openai import OpenAI
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer



random.seed(2)
np.random.seed(2)  
torch.manual_seed(2)  
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(2)  




class EmbeddingManager:
    
    

    
    def __init__(self, db_path: str, embedding_dim: int = 1024):
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        
        
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS word_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word TEXT UNIQUE,
                embedding BLOB
            )
        ''')
        
        
        self.index = faiss.IndexFlatIP(embedding_dim)  
        self.id_to_word = {}
        self.word_to_id = {}
        
        
        self._load_existing_data()
    
    def _load_existing_data(self):
        
        cursor = self.conn.execute('SELECT id, word, embedding FROM word_embeddings')
        embeddings = []
        
        for row_id, word, embedding_blob in cursor:
            embedding = pickle.loads(embedding_blob)
            embeddings.append(embedding)
            self.id_to_word[len(self.id_to_word)] = word
            self.word_to_id[word] = len(self.word_to_id)
        
        if embeddings:
            embeddings_array = np.vstack(embeddings).astype('float32')
            self.index.add(embeddings_array)
    
    def add_word_embedding(self, word: str, embedding: np.ndarray):
        
        if word in self.word_to_id:
            return  
        
        
        embedding_blob = pickle.dumps(embedding.astype('float32'))
        self.conn.execute(
            'INSERT OR IGNORE INTO word_embeddings (word, embedding) VALUES (?, ?)',
            (word, embedding_blob)
        )
        self.conn.commit()
        
        
        faiss_id = len(self.id_to_word)
        self.id_to_word[faiss_id] = word
        self.word_to_id[word] = faiss_id
        self.index.add(embedding.reshape(1, -1).astype('float32'))
    
    def search_similar_words(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        
        
        
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  
                word = self.id_to_word[idx]
                results.append((word, float(score)))
        
        return results
    
    def search_similar_words_batch(self, query_embeddings: np.ndarray, k: int = 5) -> List[List[Tuple[str, float]]]:
        
        query_embeddings = query_embeddings.astype('float32')
        scores, indices = self.index.search(query_embeddings, k)  
        results = []
        for score_row, idx_row in zip(scores, indices):
            result_row = []
            for score, idx in zip(score_row, idx_row):
                if idx != -1:
                    word = self.id_to_word[idx]
                    result_row.append((word, float(score)))
            results.append(result_row)
        return results

    
    def get_word_embedding(self, word: str) -> Optional[np.ndarray]:
        
        if word not in self.word_to_id:
            return None
        
        cursor = self.conn.execute(
            'SELECT embedding FROM word_embeddings WHERE word = ?', (word,)
        )
        row = cursor.fetchone()
        if row:
            return pickle.loads(row[0])
        return None
    
    def close(self):
        
        self.conn.close()




class MedicalTextExtractor:
    def __init__(self):
        
        model = "en_core_web_sm"
        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(f"Install the model first: python -m spacy download {model}")
            raise
    
    def extract_key_phrases(self, text: str) -> Tuple[List[str], List[str]]:
        
        
        doc = self.nlp(text)
        
        nouns = []
        verbs = []
        
        
        for chunk in doc.noun_chunks:
            
            if len(chunk.text.strip()) > 2 and not self._is_common_word(chunk.text):
                
                nouns.append(chunk.text.strip())
        
        
        for token in doc:
            if (token.pos_ in ['NOUN', 'PROPN'] and 
                len(token.text) > 2 and 
                not token.is_stop and 
                not token.is_punct and
                not self._is_common_word(token.text)):
                
                noun_text = token.text.strip()
                if noun_text not in [n.split()[-1] for n in nouns]:
                    
                    nouns.append(noun_text)
        
        
        
        for token in doc:
            if token.pos_ == 'VERB' and not token.is_stop:
                verb_phrase = self._get_verb_phrase(token)
                if verb_phrase and len(verb_phrase) > 2:
                    verbs.append(verb_phrase)
        
        
        if not verbs:
            for token in doc:
                if token.pos_ in ['VERB', 'AUX']:  
                    
                    verb_phrase = self._get_verb_phrase(token)
                    
                    if verb_phrase:
                        verbs.append(verb_phrase)
        
        
        if not verbs:
            for token in doc:
                if token.pos_ in ['VERB', 'AUX'] or token.lemma_ in ['be', 'have', 'do']:
                    
                    verb_text = token.text.strip()
                    if verb_text:
                        verbs.append(verb_text)
        
        
        medical_terms = self._extract_medical_terms(text)
        
        nouns.extend(medical_terms)
        
        
        nouns = list(set([n for n in nouns if n]))
        verbs = list(set([v for v in verbs if v]))
        long = [n for n in nouns if len(n.split()) > 6]
        nouns = [n for n in nouns if len(n.split()) <= 6]


        return nouns, verbs, long
    
    def _get_verb_phrase(self, verb_token) -> str:
        
        phrase_tokens = [verb_token]
        
        
        for child in verb_token.children:
            
            if child.dep_ in ['dobj', 'prep', 'advmod', 'aux', 'neg']:  
                phrase_tokens.append(child)
        
        
        if len(phrase_tokens) == 1:
            return verb_token.text.strip()
        
        
        phrase_tokens.sort(key=lambda x: x.i)
        return ' '.join([token.text for token in phrase_tokens])
    
    def _extract_medical_terms(self, text: str) -> List[str]:
        
        
        medical_terms = []
        
        
        patterns = [
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',  
            r'\b\w+(?:itis|osis|emia|uria|pathy|trophy|plasia)\b',  
            r'\b(?:hypo|hyper|anti|pre|post|sub|inter)\w+\b',  
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            medical_terms.extend(matches)
        
        return medical_terms
    
    def _is_common_word(self, word: str) -> bool:
        
        common_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'from', 'following', 'all', 'which', 'what', 
            'how', 'when', 'where', 'why', 'this', 'that', 'these', 'those'
        }
        return word.lower().strip() in common_words
    
    
    def process_question(self, question: str):
        
        results = {}

        nouns, verbs = self.extract_key_phrases(question)

        results['original'] = question
        results['nouns'] = nouns
        results['verbs'] = verbs

        return results


class WikipediaTextExtractor:
    def __init__(self):
        
        model = "en_core_web_sm"
        try:
            self.nlp = spacy.load(model)
        except OSError:
            print(f"Install the model first: python -m spacy download {model}")
            raise
    
    def extract_key_phrases(self, text: str) -> Tuple[List[str], List[str]]:
        
        
        doc = self.nlp(text)
        
        nouns = []
        verbs = []
        
        
        for chunk in doc.noun_chunks:
            
            if len(chunk.text.strip()) > 2 and not self._is_common_word(chunk.text):
                
                cleaned_noun = self._clean_noun_phrase(chunk.text)
                if cleaned_noun:
                    nouns.append(cleaned_noun)
        
        
        for token in doc:
            if (token.pos_ in ['NOUN', 'PROPN'] and 
                len(token.text) > 2 and 
                not token.is_stop and 
                not token.is_punct and
                not self._is_common_word(token.text)):
                
                noun_text = token.text.strip()
                
                if noun_text not in [n.split()[-1] for n in nouns]:
                    nouns.append(noun_text)
        
        
        
        for token in doc:
            if token.pos_ == 'VERB' and not token.is_stop:
                verb_phrase = self._get_verb_phrase(token)
                if verb_phrase and len(verb_phrase) > 2:
                    verbs.append(verb_phrase)
        
        
        if not verbs:
            for token in doc:
                if token.pos_ in ['VERB', 'AUX']:  
                    verb_phrase = self._get_verb_phrase(token)
                    if verb_phrase:
                        verbs.append(verb_phrase)
        
        
        if not verbs:
            for token in doc:
                if token.pos_ in ['VERB', 'AUX'] or token.lemma_ in ['be', 'have', 'do']:
                    verb_text = token.text.strip()
                    if verb_text:
                        verbs.append(verb_text)
        
        
        wiki_terms = self._extract_wikipedia_terms(text)
        nouns.extend(wiki_terms)
        
        
        nouns = list(set([n for n in nouns if n]))
        verbs = list(set([v for v in verbs if v]))
        
        
        long_phrases = [n for n in nouns if len(n.split()) > 6]
        nouns = [n for n in nouns if len(n.split()) <= 6]

        return nouns, verbs, long_phrases
    
    def _get_verb_phrase(self, verb_token) -> str:
        
        phrase_tokens = [verb_token]
        
        
        for child in verb_token.children:
            if child.dep_ in ['dobj', 'prep', 'advmod', 'aux', 'neg', 'compound']:
                phrase_tokens.append(child)
        
        
        if len(phrase_tokens) == 1:
            return verb_token.text.strip()
        
        
        phrase_tokens.sort(key=lambda x: x.i)
        return ' '.join([token.text for token in phrase_tokens])
    
    def _extract_wikipedia_terms(self, text: str) -> List[str]:
        
        wiki_terms = []
        
        
        patterns = [
            
            r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            
            r'\b(?:19|20)\d{2}\b',
            
            r'\b\w+(?:-\w+)+\b',
            
            r'\(([^)]+)\)',
            
            r'"([^"]+)"',
            
            r'\b\w+(?:ology|ography|ometry|ism|ist|ian|tion|sion)\b',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if isinstance(matches[0] if matches else None, tuple):
                
                wiki_terms.extend([match for match in matches if isinstance(match, str)])
            else:
                wiki_terms.extend(matches)
        
        
        cleaned_terms = []
        for term in wiki_terms:
            if isinstance(term, tuple):
                term = term[0] if term else ""
            cleaned_term = term.strip()
            if (len(cleaned_term) > 2 and 
                not self._is_common_word(cleaned_term) and
                not cleaned_term.isdigit()):
                cleaned_terms.append(cleaned_term)
        
        return cleaned_terms
    
    def _clean_noun_phrase(self, phrase: str) -> str:
        
        
        words = phrase.strip().split()
        
        
        while words and words[0].lower() in ['the', 'a', 'an', 'this', 'that', 'these', 'those']:
            words.pop(0)
        
        
        while words and words[-1].lower() in ['of', 'in', 'on', 'at', 'to', 'for', 'with', 'by']:
            words.pop()
        
        return ' '.join(words) if words else ""
    
    def _is_common_word(self, word: str) -> bool:
        
        common_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
            'of', 'with', 'by', 'from', 'following', 'all', 'which', 'what', 
            'how', 'when', 'where', 'why', 'this', 'that', 'these', 'those',
            'also', 'however', 'therefore', 'furthermore', 'moreover', 'additionally',
            'such', 'many', 'much', 'some', 'any', 'other', 'another', 'each',
            'every', 'most', 'more', 'less', 'few', 'several', 'various'
        }
        return word.lower().strip() in common_words

    
    def process_text(self, text: str):
        
        results = {}

        nouns, verbs, long_phrases = self.extract_key_phrases(text)

        results['original'] = text
        results['nouns'] = nouns
        results['verbs'] = verbs
        results['long_phrases'] = long_phrases

        return results

    def process_article(self, article_text: str, sentence_level: bool = True):
        
        if sentence_level:
            
            sentences = self._split_sentences(article_text)
            sentence_results = []
            all_nouns = []
            all_verbs = []
            all_long_phrases = []
            
            for sentence in sentences:
                if len(sentence.strip()) > 10:  
                    result = self.process_text(sentence)
                    sentence_results.append(result)
                    all_nouns.extend(result['nouns'])
                    all_verbs.extend(result['verbs'])
                    all_long_phrases.extend(result['long_phrases'])
            
            
            noun_freq = self._count_frequency(all_nouns)
            verb_freq = self._count_frequency(all_verbs)
            
            return {
                'sentence_results': sentence_results,
                'summary': {
                    'top_nouns': sorted(noun_freq.items(), key=lambda x: x[1], reverse=True)[:20],
                    'top_verbs': sorted(verb_freq.items(), key=lambda x: x[1], reverse=True)[:10],
                    'long_phrases': list(set(all_long_phrases))
                }
            }
        else:
            
            return self.process_text(article_text)
    
    def _split_sentences(self, text: str) -> List[str]:
        
        doc = self.nlp(text)
        return [sent.text.strip() for sent in doc.sents]
    
    def _count_frequency(self, items: List[str]) -> Dict[str, int]:
        
        freq = {}
        for item in items:
            freq[item] = freq.get(item, 0) + 1
        return freq



def init_logger(name=''):
    logger = logging.getLogger(__name__)
    
    logger.setLevel(logging.INFO)
    
    logs_dir = ROOT / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(logs_dir / '{name}-{time}.log'.format(name=name, time=time.strftime("%Y%m%d-%H%M%S")))
    handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    return logger




ROOT = Path(__file__).resolve().parent
BASE_DATASETS = ('finetune-medqa', 'finetune-medmcqa', 'finetune-MedXpertQA')
SUPPLEMENT_DATASETS = ('finetune-pubmedqa', 'finetune-bioasq')
DATASETS = BASE_DATASETS + SUPPLEMENT_DATASETS


def load_json(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return json.load(handle)


def save_json(path, value):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.write-', suffix='.tmp', delete=False) as handle:
            temporary_path = Path(handle.name)
            json.dump(value, handle, ensure_ascii=True, indent=2)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def resolve_project_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def mapping_path(dataset, output_dir):
    return Path(output_dir) / f'extracted27-train-combined-{dataset}.json'


def request_prefix(dataset):
    return f'extracted27-train-batch-combined-{dataset}-part'





def normalize_record(record):
    question = record['question']
    options = record['options']
    embedded = ''
    if 'Answer Choices:' in question:
        question, embedded = question.split('Answer Choices:', 1)
        question = question.rstrip()
    if isinstance(options, dict):
        parsed_options = dict(options)
    else:
        choices = str(options or embedded).split('Answer Choices:', 1)[-1].strip()
        pattern = r'(?ms)^\s*([A-Z])\.\s*(.*?)(?=^\s*[A-Z]\.\s*|\Z)'
        matches = re.findall(pattern, choices)
        if not matches:
            matches = re.findall(r'(?s)\(([A-Z])\)\s*(.*?)(?=\s*\([A-Z]\)\s*|\Z)', choices)
        parsed_options = {label: text.strip() for label, text in matches}
    if not parsed_options:
        raise ValueError(f'Cannot parse options for task {record.get("task_counter")}')
    answer_id = record.get('cop_id')
    if isinstance(answer_id, list):
        answer_id = answer_id[0]
    if answer_id is None:
        labels = [label for label, text in parsed_options.items() if text == str(record['answer'])]
        if len(labels) != 1:
            raise ValueError('Missing cop_id and no unique option matching the answer')
        answer_label = labels[0]
    else:
        answer_label = chr(ord('A') + int(answer_id))
    if answer_label not in parsed_options:
        raise ValueError(f'Answer {answer_label} is not in options')
    paths = []
    for raw in record['instances']:
        parts = raw.split(' => ')
        if len(parts) < 3 or len(parts) % 2 != 1:
            raise ValueError(f'Malformed KG path: {raw!r}')
        paths.append([[parts[i], parts[i + 1], parts[i + 2]] for i in range(0, len(parts) - 2, 2)])
    if not paths:
        raise ValueError('No KG paths')
    return {
        'query_counter': record['query_counter'], 'task_counter': record['task_counter'],
        'Question': question, 'Options': parsed_options,
        'Correct_Answer': {answer_label: str(record['answer'])}, 'Auxiliary_Knowledge': paths,
    }


def candidate_pair(question, result, system_prompt):
    level = result['Dependency_Level']
    source = {'Fully dependent': 'auxiliary only', 'Partially dependent': 'auxiliary plus supplemental',
              'Irrelevant': 'irrelevant or insufficient'}[level]
    qid = result['Question_ID']
    user = {'id': qid, 'question': question['Question'], 'options': question['Options'],
            'auxiliary': question['Auxiliary_Knowledge']}
    answer = {'explanation': result['Explanation'], 'source': source,
              'answer': question['Correct_Answer'] if level != 'Irrelevant' else None,
              'supplemental': result['Supplemental_Knowledge'],
              'used_auxiliary': result['Used_Auxiliary_Knowledge']}
    item = {'messages': [
        {'role': 'user', 'content': json.dumps(user, ensure_ascii=True)},
        {'role': 'assistant', 'content': json.dumps(answer, ensure_ascii=True)}], 'Question_ID': qid}
    full = {'Question_ID': qid, **question, 'Explanation': result['Explanation'], 'source': source,
            'Supplemental_Knowledge': result['Supplemental_Knowledge'],
            'Used_Auxiliary_Knowledge': result['Used_Auxiliary_Knowledge']}

    item['_system_content_for_token_count'] = system_prompt
    return item, full


def test_pair(question, qid):
    user = {'id': qid, 'question': question['Question'], 'options': question['Options'],
            'auxiliary': question['Auxiliary_Knowledge']}
    item = {'messages': [
        {'role': 'user', 'content': json.dumps(user, ensure_ascii=True)},
        {'role': 'assistant', 'content': next(iter(question['Correct_Answer']))}], 'Question_ID': qid}
    return item, {'Question_ID': qid, **question}




REQUIRED_KEYS = {
    "Question_ID",
    "Explanation",
    "Dependency_Level",
    "Supplemental_Knowledge",
    "Used_Auxiliary_Knowledge"
}

VALID_DEPENDENCY_LEVELS = {
    "Fully dependent",
    "Partially dependent",
    "Irrelevant",
}

ERROR_CONTEXT_CHARS = 80

ITEM_PREVIEW_CHARS = 160

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def strip_json_code_fence(text):
    text = text.strip()
    if "```" in text:
        lines = text.splitlines()
        fence_start = None
        fence_end = None
        for idx, line in enumerate(lines):
            if line.strip().startswith("```"):
                if fence_start is None:
                    fence_start = idx
                else:
                    fence_end = idx
                    break
        if fence_start is not None and fence_end is not None:
            return "\n".join(lines[fence_start + 1 : fence_end]).strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

def one_line_snippet(text, limit):
    snippet = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(snippet) > limit:
        return snippet[:limit] + "..."
    return snippet

def json_error_context(text, pos, radius=ERROR_CONTEXT_CHARS):
    start = max(0, pos - radius)
    end = min(len(text), pos + radius)
    marker_offset = pos - start
    context = text[start:end]
    return (
        one_line_snippet(context, radius * 2),
        marker_offset,
    )

def split_top_level_json_array_items(text):
    start = text.find("[")
    end = text.rfind("]")
    if start == -1:
        raise ValueError("answer does not contain a JSON array")
    if end == -1 or end <= start:
        end = len(text)

    items = []
    item_start = None
    depth = 0
    in_string = False
    escape = False

    for idx in range(start + 1, end):
        char = text[idx]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue

        if char in "{[":
            if depth == 0 and char == "{":
                item_start = idx
            depth += 1
            continue

        if char in "}]":
            if depth > 0:
                depth -= 1
                if depth == 0 and item_start is not None:
                    items.append(text[item_start : idx + 1])
                    item_start = None
            continue

    if in_string:
        raise ValueError("unterminated string while splitting JSON array items")
    if depth != 0:
        raise ValueError("unbalanced brackets while splitting JSON array items")

    return items

def split_json_object_blocks_by_lines(text):
    start = text.find("[")
    if start == -1:
        raise ValueError("answer does not contain a JSON array")

    end = text.rfind("]")
    if end == -1 or end <= start:
        end = len(text)

    blocks = []
    current_lines = []

    for line in text[start + 1 : end].splitlines():
        stripped = line.strip()
        starts_new_item = stripped.startswith("{")
        if starts_new_item and current_lines:
            blocks.append("\n".join(current_lines).strip().rstrip(","))
            current_lines = []

        if current_lines or starts_new_item:
            current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines).strip().rstrip(","))

    return [block for block in blocks if block]

def parse_answer_items_with_recovery(text, answer_index):
    try:
        items = split_top_level_json_array_items(text)
    except ValueError as exc:
        print(f"[Recovery Warning] answer #{answer_index}: {exc}; trying line-based object recovery")
        items = split_json_object_blocks_by_lines(text)

    parsed_results = []

    for item_index, item_text in enumerate(items, start=1):
        try:
            parsed_results.append(json.loads(item_text))
        except json.JSONDecodeError as exc:
            context, marker_offset = json_error_context(item_text, exc.pos)
            print(
                f"[Parse Error] answer #{answer_index}, item #{item_index}: {exc.msg}: "
                f"line {exc.lineno} column {exc.colno} (char {exc.pos})"
            )
            print(
                f"  item starts with: {one_line_snippet(item_text.lstrip(), ITEM_PREVIEW_CHARS)}"
            )
            print(f"  error context: {context}")
            print(f"  error marker: {' ' * marker_offset}^")
        except Exception as exc:
            print(f"[Parse Error] answer #{answer_index}, item #{item_index}: {exc}")
            print(
                f"  item starts with: {one_line_snippet(item_text.lstrip(), ITEM_PREVIEW_CHARS)}"
            )

    return parsed_results

def load_raw_answers(input_path):
    with input_path.open("r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return []

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return [line.strip() for line in content.splitlines() if line.strip()]

    if isinstance(data, list):
        return data

    raise ValueError(f"Unsupported input format: top-level JSON must be a list, got {type(data).__name__}")

def parse_one_answer(raw_answer, answer_index):
    if isinstance(raw_answer, list):
        return raw_answer

    if not isinstance(raw_answer, str):
        raise ValueError(f"Answer {answer_index} is not a string or list: {type(raw_answer).__name__}")

    text = strip_json_code_fence(raw_answer)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        context, marker_offset = json_error_context(text, exc.pos)
        print(
            f"[Parse Error] answer #{answer_index}: {exc.msg}: "
            f"line {exc.lineno} column {exc.colno} (char {exc.pos})"
        )
        print(f"  error context: {context}")
        print(f"  error marker: {' ' * marker_offset}^")
        parsed = parse_answer_items_with_recovery(text, answer_index)

    if not isinstance(parsed, list):
        raise ValueError(f"Answer {answer_index} must parse to a JSON array")
    return parsed

def collect_results(raw_answers):
    all_results = []
    for answer_index, raw_answer in enumerate(raw_answers, start=1):
        try:
            parsed_results = parse_one_answer(raw_answer, answer_index)
        except Exception as exc:
            print(f"[Parse Error] answer #{answer_index}: {exc}")
            continue

        for item_index, item in enumerate(parsed_results, start=1):
            if not isinstance(item, dict):
                print(f"[Format Error] answer #{answer_index}, item #{item_index}: item is not a JSON object")
                continue
            all_results.append(item)
    return all_results

def validate_results(results):
    dependency_counter = Counter()
    explanation_not_null_count = 0
    question_ids = []
    non_irrelevant_results = []
    irrelevant_with_extra_results = []
    non_irrelevant_with_null_results = []

    for idx, result in enumerate(results, start=1):
        missing_keys = REQUIRED_KEYS - set(result.keys())
        if missing_keys:
            print(f"[Key Error] result #{idx}: missing keys {sorted(missing_keys)}")

        question_id = result.get("Question_ID")
        if isinstance(question_id, int):
            question_ids.append(question_id)
        else:
            print(f"[Question_ID Error] result #{idx}: Question_ID is not an integer: {question_id!r}")

        dependency_level = result.get("Dependency_Level")
        if dependency_level not in VALID_DEPENDENCY_LEVELS:
            print(f"[Dependency_Level Error] result #{idx}, Question_ID={question_id}: {dependency_level!r}")
        else:
            dependency_counter[dependency_level] += 1

        if result.get("Explanation") is not None:
            explanation_not_null_count += 1

        explanation = result.get("Explanation")
        supplemental_knowledge = result.get("Supplemental_Knowledge")
        Auxiliary_Knowledge = result.get("Used_Auxiliary_Knowledge")

        if not missing_keys and ((dependency_level == "Partially dependent" and explanation is not None and supplemental_knowledge is not None and Auxiliary_Knowledge is not None) or (
            dependency_level == "Fully dependent" and explanation is not None and supplemental_knowledge is None and Auxiliary_Knowledge is not None) or (
            dependency_level == "Irrelevant" and explanation is not None and supplemental_knowledge is None and Auxiliary_Knowledge is None)):




            non_irrelevant_results.append(result)



        if dependency_level == "Irrelevant" and (
            explanation is not None or supplemental_knowledge is not None
        ):
            irrelevant_with_extra_results.append(result)

        if (dependency_level == "Partially dependent" and (explanation is None or supplemental_knowledge is None)) or (
            dependency_level == "Fully dependent" and explanation is None) :
            non_irrelevant_with_null_results.append(result)

    return (
        dependency_counter,
        explanation_not_null_count,
        question_ids,
        non_irrelevant_results,
        irrelevant_with_extra_results,
        non_irrelevant_with_null_results,
    )

def print_missing_question_ids(question_ids):
    if not question_ids:
        print("[Question_ID Warning] no valid integer Question_ID found")
        return

    unique_ids = sorted(set(question_ids))
    missing_ids = [
        question_id
        for question_id in range(unique_ids[0], unique_ids[-1] + 1)
        if question_id not in set(unique_ids)
    ]

    duplicate_ids = sorted(
        question_id
        for question_id, count in Counter(question_ids).items()
        if count > 1
    )

    if missing_ids:
        print(f"[Question_ID Warning] missing Question_ID values: {missing_ids}")
    else:
        print("[Question_ID] continuous, no missing values")

    if duplicate_ids:
        print(f"[Question_ID Warning] duplicate Question_ID values: {duplicate_ids}")

def default_output_path(input_path):
    return input_path.with_name(input_path.name + ".non_irrelevant.json")

def default_irrelevant_with_extra_output_path(input_path):
    return input_path.with_name(input_path.name + ".irrelevant_with_extra.json")

def default_non_irrelevant_with_null_output_path(input_path):
    return input_path.with_name(input_path.name + ".non_irrelevant_with_null.json")

def save_json_list(output_path, data):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
