import tiktoken
from transformers import AutoTokenizer




TOKENIZER_PATH = None
TOKEN_THRESHOLDS = [1000, 2010, 3030, 4070]
MAX_MESSAGES_TOKEN_LEN = 2010
TOKEN_COUNT_SYSTEM_CONTENT_KEY = "_system_content_for_token_count"

FINETUNE_GPT_SYSTEM = 'You will receive some medical single-choice questions with auxiliary knowledge extracted from a knowledge graph. For each question, determine whether the auxiliary knowledge is useful for deriving the given correct answer, then output the reasoning path.\n\nReturn a JSON array in the same order as the input.\n\nEach item must contain exactly these keys:\n{\n"Question_ID": integer,\n"Explanation": string or null,\n"Dependency_Level": "Fully dependent" | "Partially dependent" | "Irrelevant",\n"Supplemental_Knowledge": null or [["Sup_Entity1", "Sup_Relation", "Sup_Entity2"], ...],\n"Used_Auxiliary_Knowledge": null or [\n[["Aux_Entity1", "Aux_Relation1", "Aux_Entity2"], ["Aux_Entity2", "Aux_Relation2", "Aux_Entity3"]],\n...\n]\n}\nDecision rules:\n1. Fully dependent: choose this only if the correct answer can be inferred entirely from the auxiliary knowledge. Set "Supplemental_Knowledge" to null. In "Explanation", describe how the used auxiliary knowledge leads to the correct answer.\n2. Partially dependent: choose this if the auxiliary knowledge is relevant but not sufficient. Add only the necessary medical knowledge as triples in "Supplemental_Knowledge". In "Explanation", describe how the used auxiliary knowledge and the supplemental knowledge together lead to the correct answer.\n3. Irrelevant: choose this if the auxiliary knowledge is unrelated to the question or does not help identify the correct answer. Set both "Explanation" and "Supplemental_Knowledge" to null.\n\nImportant:\nDo not force the use of irrelevant auxiliary knowledge.\nFocus only on reasoning for the given correct answer, not on explaining all options.\nWrite the "Explanation" from the perspective of a test taker reasoning toward the answer. Do not reveal that the correct answer was given in advance.\nOutput only valid JSON, with no extra text.\n'

GPT_USER = 'Please process the following medical single-choice questions according to the system instructions.'

FINETUNE_TRAIN_SYSTEM = '\nAnswer the medical single-choice question using auxiliary knowledge. Use reliable medical knowledge only to supplement relevant auxiliary knowledge. Never answer from model knowledge alone. Never guess or fabricate. If auxiliary knowledge is irrelevant or your knowledge is insufficient, set the answer-related fields to null.\n\nTriple = [entity, relation, entity]. Path = list[triple]. Return valid JSON only:\n{\n  "explanation": string,\n  "source": "auxiliary only" | "auxiliary plus supplemental" | "irrelevant or insufficient",\n  "answer": null | {"letter": "text"},\n  "supplemental": null | list[triple],\n  "used_auxiliary": null | list[path]\n}\n'

def messages_to_text(messages, system_content=None):
    messages_for_count = messages
    if system_content:
        messages_for_count = [{'role': 'system', 'content': system_content}] + messages
    return '\n'.join((f"{message.get('role', '')}: {message.get('content', '')}" for message in messages_for_count))

def build_token_counter():
    if TOKENIZER_PATH:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
        return (lambda text: len(tokenizer.encode(text, add_special_tokens=False)), TOKENIZER_PATH)
    encoding = tiktoken.get_encoding('cl100k_base')
    return (lambda text: len(encoding.encode(text)), 'tiktoken cl100k_base')

def count_messages_over_thresholds(transformed_data_list, all_data_list, thresholds):
    count_tokens, tokenizer_name = build_token_counter()
    counts = {threshold: 0 for threshold in thresholds}
    max_token_len = 0
    max_token_question_id = None
    for idx, item in enumerate(transformed_data_list):
        system_content = item.pop(TOKEN_COUNT_SYSTEM_CONTENT_KEY, '')
        token_len = count_tokens(messages_to_text(item['messages'], system_content))
        item['messages_token_len'] = token_len
        all_data_list[idx]['messages_token_len'] = token_len
        if token_len > max_token_len:
            max_token_len = token_len
            max_token_question_id = item.get('Question_ID')
        for threshold in thresholds:
            if token_len > threshold:
                counts[threshold] += 1
    print('tokenizer:', tokenizer_name)
    print('messages token length statistics:')
    for threshold in thresholds:
        print(f'> {threshold}: {counts[threshold]}')
    print('max messages token length:', max_token_len, 'Question_ID:', max_token_question_id)
    return counts

def filter_messages_by_token_len(transformed_data_list, max_token_len):
    filtered_data = [item for item in transformed_data_list if item.get('messages_token_len', 0) <= max_token_len]
    removed_count = len(transformed_data_list) - len(filtered_data)
    print(f'removed messages token length > {max_token_len}: {removed_count}')
    print(f'remaining data: {len(filtered_data)}')
    return filtered_data


