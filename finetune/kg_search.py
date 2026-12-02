import os
import json
from pathlib import Path
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, set_seed
from util import EmbeddingManager, WikipediaTextExtractor, init_logger
from data_kg import initialize_kg_system, find_matching_paths_between_entities
from data_qa import QADataset, load_dataset_configs


import random
random.seed(2)
np.random.seed(2)
torch.manual_seed(2)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(2)
set_seed(2)

embedding_cache = {}
EMBEDDING_BATCH_SIZE = 256

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def get_sentence_embeddings(sentences, model, tokenizer, device):
    inputs = tokenizer(sentences, return_tensors='pt', padding=True, truncation=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state
    sentence_embeddings = hidden_states[:, 0, :]
    return sentence_embeddings

def precompute_embedding_cache(sentences, model, tokenizer, device, batch_size=EMBEDDING_BATCH_SIZE):

    normalized_sentences = [str(sentence) for sentence in sentences if sentence is not None]
    missing_sentences = []
    seen = set()
    for sentence in normalized_sentences:
        if sentence not in embedding_cache and sentence not in seen:
            missing_sentences.append(sentence)
            seen.add(sentence)
    if not missing_sentences:
        return
    model.eval()
    for i in range(0, len(missing_sentences), batch_size):
        batch = missing_sentences[i:i + batch_size]
        try:
            embeddings = get_sentence_embeddings(batch, model, tokenizer, device)
            embeddings = embeddings.detach().cpu().numpy().astype('float32', copy=False)
            for sentence, embedding in zip(batch, embeddings):
                embedding_cache[sentence] = embedding
        except Exception as e:
            print(f'Error occurred while precomputing embeddings: {e}')
            print('sentences:', batch)

def get_embedding_cached(sentences, model, tokenizer, device):

    normalized_sentences = [str(sentence) for sentence in sentences]
    precompute_embedding_cache(normalized_sentences, model, tokenizer, device)
    return np.vstack([embedding_cache[sentence] for sentence in normalized_sentences]).astype('float32', copy=False)

def deduplicate_nouns(nouns_list):

    word_score_dict = {}
    for word, score in nouns_list:
        if word not in word_score_dict or score > word_score_dict[word]:
            word_score_dict[word] = score
    return [(word, word_score_dict[word]) for word in sorted(word_score_dict.keys())]

def high_similarly_result(target_noun, result_list, lower_oundary):
    same_bool = False
    high_similarly_list = []
    for noun, score in result_list:
        if score >= 10000000.0:
            print('!!!!!!!Warning: The similarity overpasses the boundary!!!!!!!', score)
        elif noun == target_noun:
            same_bool = True
        elif score >= lower_oundary:
            high_similarly_list.append([noun, score])
    return (same_bool, high_similarly_list)

def get_similar_words_noun(nouns, model, tokenizer, device, k, manager, lower_oundary):
    if len(nouns) == 0:
        return []
    nouns_embeddings = get_embedding_cached(nouns, model, tokenizer, device)
    if len(nouns_embeddings) > 1:
        batch_results = manager.search_similar_words_batch(nouns_embeddings, k)
        all_similar_nouns = []
        all_same_nouns_set = set()
        all_high_similarly_nouns = []
        for i in range(len(batch_results)):
            result_list = batch_results[i]
            all_similar_nouns.extend(result_list)
            same_bool, high_similarly_list = high_similarly_result(nouns[i], result_list, lower_oundary)
            if same_bool:
                all_same_nouns_set.add(nouns[i])
            all_high_similarly_nouns.extend(high_similarly_list)
    else:
        all_similar_nouns = manager.search_similar_words(nouns_embeddings[0], k)
        same_bool, all_high_similarly_nouns = high_similarly_result(nouns[0], all_similar_nouns, lower_oundary)
        all_same_nouns_set = set()
        if same_bool:
            all_same_nouns_set.add(nouns[0])
    deduped_nouns = [[x, 10000000.0] for x in all_same_nouns_set]
    deduped_nouns.extend(all_high_similarly_nouns)
    deduped_nouns = deduplicate_nouns(deduped_nouns)
    deduped_nouns = sorted(deduped_nouns, key=lambda x: x[1], reverse=True)

    return (deduped_nouns, len(all_same_nouns_set))

def get_all_rules(classed_rules):
    rule_bodies_by_len = defaultdict(set)
    rule_body_to_rule = defaultdict(set)
    selected_rules = []
    for head in classed_rules:
        for bodys in classed_rules[head]:
            rule_selected = [head] + list(bodys[2:])
            score = bodys[0]
            selected_rules.append((rule_selected, score))
            body = tuple(bodys[2:])
            l = len(body)
            rule_bodies_by_len[l].add(body)
            rule_body_to_rule[body].add(head)
    return (rule_bodies_by_len, rule_body_to_rule)

def prepare_question_for_batch(data, counter, extractor):
    question = data['question']
    correct_answer = str(data['answer'][1])
    options = data['options']
    exp = data['answer'][2]
    cop_id = data['answer'][0]
    nouns_q, verbs_q, long_q = extractor.extract_key_phrases(question)
    if len(correct_answer.split(' ')) >= 4:
        nouns_a, verbs_a, long_a = extractor.extract_key_phrases(correct_answer)
    else:
        nouns_a = [correct_answer]
    if len(nouns_a) == 0 or len(nouns_q) == 0:
        print(f'Warning: Fail to extract words from question {counter}: {question} ++ Answer: {correct_answer}')
        return None
    return {
        'data': data,
         'counter': counter,
         'question': question,
         'correct_answer': correct_answer,
         'options': options,
         'exp': exp,
         'cop_id': cop_id,
         'nouns_q': sorted(list(set(nouns_q))),
         'nouns_a': sorted(list(set(nouns_a)))
    }

def precompute_prepared_question_embeddings(prepared_items, model, tokenizer, device):
    batch_nouns = []
    for prepared in prepared_items:
        batch_nouns.extend(prepared['nouns_q'])
        batch_nouns.extend(prepared['nouns_a'])
    precompute_embedding_cache(batch_nouns, model, tokenizer, device)

def process_prepared_question(
    prepared,
    model,
    tokenizer,
    device,
    manager_nouns,
    kg_db,
    cached_index,
    top_k_similar,
    rule_bodies_by_len,
    rule_body_to_rule,
    lower_oundary,
    yesno
):
    data = prepared['data']
    counter = prepared['counter']
    question = prepared['question']
    correct_answer = prepared['correct_answer']
    options = prepared['options']
    exp = prepared['exp']
    cop_id = prepared['cop_id']
    nouns_q = prepared['nouns_q']
    nouns_a = prepared['nouns_a']
    similar_nouns_score_q, len_all_same_nouns_set_q = get_similar_words_noun(
        nouns_q,
         model,
         tokenizer,
         device,
         top_k_similar,
         manager_nouns,
         lower_oundary
    )
    if yesno:
        similar_nouns_score_a = similar_nouns_score_q
        len_all_same_nouns_set_a = len_all_same_nouns_set_q
    else:
        similar_nouns_score_a, len_all_same_nouns_set_a = get_similar_words_noun(
            nouns_a,
             model,
             tokenizer,
             device,
             top_k_similar,
             manager_nouns,
             lower_oundary
        )
    if len(similar_nouns_score_a) == 0 or len(similar_nouns_score_q) == 0:
        print(f'Warning: Fail to find similar words for question {counter}: {question} ++ Answer: {correct_answer}')
        return None
    limit = 10
    min_len = 2
    max_len = 2
    max_paths_per_pair = 10000000000
    sampled_instances = find_matching_paths_between_entities(
        kg_db,
         cached_index,
         similar_nouns_score_q,
         similar_nouns_score_a,
         rule_bodies_by_len,
         rule_body_to_rule,
         min_len,
         max_len,
         max_paths_per_pair,
         limit,
         exclude_same_endpoints=yesno
    )
    print(
        'record:',
         len_all_same_nouns_set_q,
         len(similar_nouns_score_q),
         len_all_same_nouns_set_a,
         len(similar_nouns_score_a),
         len(sampled_instances)
    )
    if len(sampled_instances) != 0:
        return {
            'options': options,
             'filtered_bool': [len_all_same_nouns_set_q, len(similar_nouns_score_q), len_all_same_nouns_set_a, len(similar_nouns_score_a), len(sampled_instances)],
             'cop': correct_answer,
             'used_instances': sampled_instances,
             'counter': counter,
             'messages': data['question'],
             'exp': exp,
             'cop_id': cop_id
        }
    print('No matching paths found')
    return None

def process_llm_result(
    query_counter,
    result,
    questions_log_path,
    answers_log_path,
    matching_stats_log_path,
    kg_paths_log_path
):

    options = result['options']
    filtered_bool = result['filtered_bool']
    cop = result['cop']
    used_instances = result['used_instances']
    task_counter = result['counter']
    messages = result['messages']
    exp = result['exp']
    cop_id = result['cop_id']
    instances = []
    for used_instance in used_instances:
        sampled = str(used_instance['path'][0])
        for idx in range(len(used_instance['relations'])):
            sampled += ' => ' + str(used_instance['relations'][idx]) + ' => ' + str(used_instance['path'][idx + 1])
        instances.append(sampled)
    print('question:', messages)
    print('answer:', cop)
    print('record:', filtered_bool)
    print('instances:', instances)
    with open(questions_log_path, 'a', encoding='utf-8') as f:
        f.write(f'{(task_counter, str(messages) + str(options))}\n')
    with open(answers_log_path, 'a', encoding='utf-8') as f:
        f.write(f'{(task_counter, cop)}\n')
    with open(matching_stats_log_path, 'a', encoding='utf-8') as f:
        f.write(f'{(task_counter, filtered_bool)}\n')
    with open(kg_paths_log_path, 'a', encoding='utf-8') as f:
        f.write(f'{(task_counter, instances)}\n')
    return {
        'query_counter': query_counter,
        'task_counter': task_counter,
        'record': filtered_bool,
        'question': messages,
        'options': options,
        'answer': cop,
        'exp': exp,
        'instances': instances,
        'cop_id': cop_id,
    }

def run(args, yesno):
    
    
    os.chdir(ROOT)
    script_dir = str(ROOT)
    root_path = os.path.join(script_dir, 'datasets') + os.sep
    kg_name = 'primeKG'
    kg_dataset_path = root_path + kg_name + '/'
    embedding_path = os.path.join(script_dir, 'embeddings', kg_name) + os.sep
    model_path = args.model_path
    if not os.path.isabs(model_path):
        local_model_path = os.path.join(script_dir, model_path)
        if os.path.exists(local_model_path):
            model_path = local_model_path
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path)
    print('Successfully load model for semantic embedding')
    model.to(device)
    extractor = WikipediaTextExtractor()
    print('Initializing embedding managers...')
    manager_nouns = EmbeddingManager(embedding_path + '/entity_list_embeddings.db')
    manager_verbs = EmbeddingManager(embedding_path + '/relation_list_embeddings.db')
    print('Embedding managers initialized')
    print('Initializing KG system...')
    kg_db, cached_index = initialize_kg_system(kg_dataset_path, embedding_path)
    print('KG system initialized')
    print('Loading rules...')
    classed_rules = {}
    with open(kg_dataset_path + 'rule-file.txt', 'r', encoding='utf-8') as f:
        for line in f:
            if len(line.strip().split('\t')) == 4:
                num1, num2, score, rule = line.strip().split('\t')
                body = rule.split(' <= ')[1].split(', ')
                if body[0][-2] != 'A' or body[1][-2] != 'Y':
                    continue
                head = rule.split(' <= ')[0].split('(')[0].replace('_', ' ').replace('+', '-')
                if head not in classed_rules:
                    classed_rules[head] = []
                classed_rules[
                    head
                ].append(
                    [float(score), [0.0, float(score)], *[b.split('(')[0].replace('_', ' ').replace('+', '-') for b in body]]
                )
    rule_bodies_by_len, rule_body_to_rule = get_all_rules(classed_rules)
    print('Loading QA dataset...')
    object_dataset_name = args.object_dataset_name
    dataset_configs = load_dataset_configs()
    dataset_names = dataset_configs.keys()
    assert object_dataset_name in dataset_names
    logger = init_logger(name=object_dataset_name)
    logger.info('Start reasoning generation for dataset: ' + object_dataset_name)
    qa_dataset = QADataset(**dataset_configs[object_dataset_name])
    result_folder = args.result_folder + '/'
    kg_results_path = result_folder + 'kg_results.json'
    questions_log_path = result_folder + 'questions_log.txt'
    answers_log_path = result_folder + 'answers_log.txt'
    matching_stats_log_path = result_folder + 'matching_stats_log.txt'
    kg_paths_log_path = result_folder + 'kg_paths_log.txt'
    counter = args.begin_task_counter
    query_counter = args.begin_query_counter
    last_snapshot_task_counter = 0
    all_results = []
    top_k_similar = 10
    limit = args.limit
    batch_size = max(1, args.batch_size)
    query_limit = args.query_limit
    lower_oundary = args.lower_oundary
    print('test_set_path:', object_dataset_name)
    print(f'Processing limit: {limit}, batch_size: {batch_size}')
    print(f'top_k_similar: {top_k_similar}')
    if not os.path.exists(result_folder):
        os.makedirs(result_folder)
    dataset_index = max(0, args.begin_task_counter)
    dataset_len = len(qa_dataset)
    with tqdm(desc='progress', total=limit) as pbar:
        while counter < limit and query_counter <= query_limit:
            prepared_batch = []
            while len(prepared_batch) < batch_size and counter < limit:
                if dataset_index >= dataset_len:
                    break
                data = qa_dataset[dataset_index]
                dataset_index += 1
                counter += 1
                pbar.update(1)
                prepared = prepare_question_for_batch(data, counter, extractor)
                if prepared is not None:
                    prepared_batch.append(prepared)
            if not prepared_batch:
                break
            precompute_prepared_question_embeddings(prepared_batch, model, tokenizer, device)
            for prepared in prepared_batch:
                if query_counter > query_limit:
                    break
                result = process_prepared_question(
                    prepared,
                    model,
                    tokenizer,
                    device,
                    manager_nouns,
                    kg_db,
                    cached_index,
                    top_k_similar,
                    rule_bodies_by_len,
                    rule_body_to_rule,
                    lower_oundary,
                    yesno
                )
                if result == None:
                    continue
                query_counter += 1
                all_result = process_llm_result(
                    query_counter,
                    result,
                    questions_log_path,
                    answers_log_path,
                    matching_stats_log_path,
                    kg_paths_log_path
                )
                all_results.append(all_result)
            if counter - last_snapshot_task_counter >= 500:
                last_snapshot_task_counter = counter
                kg_results_snapshot_path = result_folder + f'kg_results_snapshot_{counter}.json'
                with open(kg_results_snapshot_path, 'w', encoding='utf-8') as f:
                    json.dump(all_results, f, indent=2)
    with open(kg_results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    print('save:', kg_results_path)
    manager_nouns.close()
    manager_verbs.close()
    kg_db.close()
    print('All done!')
    return all_results

