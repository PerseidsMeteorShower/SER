import argparse
import json
import random

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from util import ROOT, EmbeddingManager, resolve_project_path

BATCH_SIZE = 32
SAVE_BATCH_SIZE = 1000


def get_sentence_embeddings(sentences, model, tokenizer, device):
    inputs = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state
    sentence_embeddings = hidden_states[:, 0, :]
    return sentence_embeddings


def generate_embeddings(data_name, model, tokenizer, device):
    file_path = ROOT / 'datasets' / 'primeKG' / (data_name + '.txt')
    save_dir = ROOT / 'embeddings' / 'primeKG'
    with file_path.open('r', encoding='utf-8') as handle:
        sentences = json.load(handle)
    if not sentences:
        raise ValueError(f'No entries in {file_path}')
    save_dir.mkdir(parents=True, exist_ok=True)
    first_batch = sentences[:BATCH_SIZE]
    first_embeddings = get_sentence_embeddings(first_batch, model, tokenizer, device)
    embedding_dim = first_embeddings.shape[1]
    del first_embeddings
    db_path = save_dir / (data_name + '_embeddings.db')
    embedding_manager = EmbeddingManager(str(db_path), embedding_dim=embedding_dim)
    try:
        for start in tqdm(range(0, len(sentences), SAVE_BATCH_SIZE),
                          desc=f'Processing {data_name}', unit='batch'):
            batch_sentences = sentences[start:start + SAVE_BATCH_SIZE]
            if len(batch_sentences) > BATCH_SIZE:
                batch_embeddings = []
                for index in range(0, len(batch_sentences), BATCH_SIZE):
                    mini_batch = batch_sentences[index:index + BATCH_SIZE]
                    batch_embeddings.append(
                        get_sentence_embeddings(mini_batch, model, tokenizer, device)
                    )
                current_embeddings = torch.cat(batch_embeddings, dim=0)
                del batch_embeddings
            else:
                current_embeddings = get_sentence_embeddings(
                    batch_sentences, model, tokenizer, device
                )
            for sentence, embedding in zip(batch_sentences, current_embeddings):
                embedding_manager.add_word_embedding(sentence, embedding.cpu().numpy())
            del current_embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        embedding_manager.close()
    print('Saved embeddings to database:', db_path)


def main():
    parser = argparse.ArgumentParser(
        description='Generate PrimeKG entity and relation embedding databases.'
    )
    parser.add_argument('--model_path', default='MedEmbed_large_v0_1',
                        help='Embedding model path, relative to the release root, or model ID.')
    args = parser.parse_args()
    random.seed(2)
    np.random.seed(2)
    torch.manual_seed(2)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    model_path = args.model_path
    local_model_path = resolve_project_path(model_path)
    if local_model_path.exists():
        model_path = str(local_model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    model.to(device)
    for data_name in ('entity_list', 'relation_list'):
        generate_embeddings(data_name, model, tokenizer, device)


if __name__ == '__main__':
    main()
