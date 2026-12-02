import json
import pandas as pd
import glob
import os
import argparse
import random
import sqlite3
import pickle
from collections import defaultdict
import sys

random.seed(2)



class KGDatabase:
    def __init__(self, db_path='kg_database.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_database()
        self._cache = {}
        
    def _init_database(self):
        
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                head TEXT NOT NULL,
                relation TEXT NOT NULL,
                tail TEXT NOT NULL,
                UNIQUE(head, relation, tail)
            )
        ''')
        
        
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_head ON facts (head)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_relation ON facts (relation)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_head_relation ON facts (head, relation)')
        self.conn.execute('CREATE INDEX IF NOT EXISTS idx_tail ON facts (tail)')
        self.conn.commit()
    
    def load_from_dataframe(self, df_all):
        
        df_all.to_sql('facts', self.conn, if_exists='replace', index=False)
        self._init_database()  
        self._clear_cache()
    
    def add_facts(self, facts_list):
        
        self.conn.executemany(
            'INSERT OR IGNORE INTO facts (head, relation, tail) VALUES (?, ?, ?)',
            facts_list
        )
        self.conn.commit()
        self._clear_cache()

    def add_facts_zero(self, facts_list):
        
        status_list = []
        for head, relation, tail in facts_list:
            cursor = self.conn.execute(
                'SELECT 1 FROM facts WHERE head=? AND relation=? AND tail=?',
                (head, relation, tail)
            )
            exists = cursor.fetchone()
            if exists:
                status_list.append(1)
            else:
                self.conn.execute(
                    'INSERT INTO facts (head, relation, tail) VALUES (?, ?, ?)',
                    (head, relation, tail)
                )
                status_list.append(0)
        self.conn.commit()
        self._clear_cache()
        return status_list
    
    def check_facts_zero(self, facts_list):
        
        status_list = []
        for head, relation, tail in facts_list:
            cursor = self.conn.execute(
                'SELECT 1 FROM facts WHERE head=? AND relation=? AND tail=?',
                (head, relation, tail)
            )
            exists = cursor.fetchone()
            if exists:
                status_list.append(1)
            else:
                status_list.append(0)
        return status_list

    
    def batch_query_heads(self, head_list, relation=None):
        
        placeholders = ','.join(['?' for _ in head_list])
        if relation:
            query = f'SELECT head, relation, tail FROM facts WHERE head IN ({placeholders}) AND relation = ?'
            params = head_list + [relation]
        else:
            query = f'SELECT head, relation, tail FROM facts WHERE head IN ({placeholders})'
            params = head_list
        
        cursor = self.conn.execute(query, params)
        return cursor.fetchall()
    
    def get_tails_by_head_relation(self, head, relation):
        
        cache_key = (head, relation)
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        cursor = self.conn.execute(
            'SELECT tail FROM facts WHERE head = ? AND relation = ?',
            (head, relation)
        )
        result = [row[0] for row in cursor.fetchall()]
        self._cache[cache_key] = result
        return result
    
    def batch_check_multiple_facts(self, head_list):
        
        placeholders = ','.join(['?' for _ in head_list])
        query = f'''
            SELECT head, COUNT(*) as fact_count 
            FROM facts 
            WHERE head IN ({placeholders}) 
            GROUP BY head
            HAVING COUNT(*) > 1
        '''
        cursor = self.conn.execute(query, head_list)
        
        return [row[0] for row in cursor.fetchall()]
    
    def has_no_fact(self, head):
        
        cursor = self.conn.execute(
            'SELECT COUNT(*) FROM facts WHERE head = ?',
            (head,)
        )
        count = cursor.fetchone()[0]
        
        
        return count <= 0
    
    def batch_check_single_facts_by_relations(self, relation_list):
        
        placeholders = ','.join(['?' for _ in relation_list])
        query = f'''
            SELECT relation, COUNT(*) as fact_count 
            FROM facts 
            WHERE relation IN ({placeholders}) 
            GROUP BY relation
        '''
        cursor = self.conn.execute(query, relation_list)
        results = cursor.fetchall()
        
        
        result_dict = {}
        for relation in relation_list:
            result_dict[relation] = 0  
        
        
        for relation, count in results:
            result_dict[relation] = count
        
        
        return [relation for relation, count in result_dict.items() if count <= 1]
    
    def has_no_fact_by_relation(self, relation):
        
        cursor = self.conn.execute(
            'SELECT COUNT(*) FROM facts WHERE relation = ?',
            (relation,)
        )
        count = cursor.fetchone()[0]
        return count <= 0
  

    def _clear_cache(self):
        
        self._cache.clear()
    
    def close(self):
        self.conn.close()


class CachedKGIndex:
    def __init__(self, kg_db, cache_file='kg_index_cache.pkl'):
        self.kg_db = kg_db
        self.cache_file = cache_file
        self.head_relation_index = self._load_or_build_index()
        self._rebuild_edge_indexes()
        
    def _load_or_build_index(self):
        
        if os.path.exists(self.cache_file):
            try:
                print("Loading existing index...")
                with open(self.cache_file, 'rb') as f:
                    index = pickle.load(f)
                print("Index loaded")
                return index
            except:
                pass
        
        return self._build_index()
    
    def _build_index(self):
        
        print("Building new index...")
        index = defaultdict(list)
        
        cursor = self.kg_db.conn.execute('SELECT head, relation, tail FROM facts')
        for head, relation, tail in cursor:
            index[(head, relation)].append(tail)
        
        
        with open(self.cache_file, 'wb') as f:
            pickle.dump(dict(index), f, protocol=pickle.HIGHEST_PROTOCOL)
        
        print("Index built")
        return dict(index)

    def _rebuild_edge_indexes(self):
        
        
        self.head_to_edges = defaultdict(list)
        self.tail_to_edges = defaultdict(list)

        for (head, relation), tails in self.head_relation_index.items():
            for tail in tails:
                self.head_to_edges[head].append((tail, relation))
                self.tail_to_edges[tail].append((head, relation))

        
    
    def update_index(self, new_facts):
        
        for head, relation, tail in new_facts:
            key = (head, relation)
            if key not in self.head_relation_index:
                self.head_relation_index[key] = []
            if tail not in self.head_relation_index[key]:
                self.head_relation_index[key].append(tail)
                self.head_to_edges[head].append((tail, relation))
                self.tail_to_edges[tail].append((head, relation))
        
        
        with open(self.cache_file, 'wb') as f:
            pickle.dump(self.head_relation_index, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    def get_tails(self, head, relation):
        
        return self.head_relation_index.get((head, relation), [])
    
    def batch_get_tails(self, head_relation_pairs):
        
        result = {}
        for head, relation in head_relation_pairs:
            result[(head, relation)] = self.get_tails(head, relation)
        return result





def load_large_facts_to_db(facts_file, kg_db, chunksize=100000):
    
    print(f"Loading {facts_file} in chunks...")

    total_rows = 0
    with pd.read_csv(
        facts_file, sep='\t', header=None,
        names=['head', 'relation', 'tail'], chunksize=chunksize,
    ) as chunks:
        for i, chunk in enumerate(chunks, start=1):
            chunk = chunk.dropna().drop_duplicates()
            if not chunk.empty:
                kg_db.add_facts(chunk.itertuples(index=False, name=None))
                total_rows += len(chunk)
                if i % 10 == 0:
                    print(f"Processed {i} chunks, {total_rows} records")

    print(f"Large facts file loaded: {total_rows} records")
    return True



def initialize_kg_system(dataset_path, embedding_path='', *, need_reload=True):
    
    db_path = os.path.join(embedding_path, 'kg_database.db')
    cache_path = os.path.join(embedding_path, 'kg_index_cache.pkl')
    first_build = not os.path.exists(db_path)
    if first_build:
        if not need_reload:
            raise FileNotFoundError(
                f"KG database not found: {db_path}. Set need_reload=True to build it."
            )
        facts_file = os.path.join(dataset_path, 'facts.txt')
        file_size = os.path.getsize(facts_file)
        if embedding_path:
            os.makedirs(embedding_path, exist_ok=True)

    kg_db = KGDatabase(db_path)
    stage = 'import facts into SQLite'
    try:
        if first_build:
            if file_size > 50 * 1024 * 1024:
                load_large_facts_to_db(facts_file, kg_db)
            else:
                df_all = pd.read_csv(
                    facts_file, sep='\t', header=None, names=['head', 'relation', 'tail'],
                ).dropna().drop_duplicates()
                kg_db.add_facts(df_all.itertuples(index=False, name=None))
        else:
            print("Using existing database")

        final_count = kg_db.conn.execute('SELECT COUNT(*) FROM facts').fetchone()[0]
        print(f"Final database count: {final_count}")
        stage = 'initialize the KG index'
        cached_index = CachedKGIndex(kg_db, cache_path)
    except Exception as exc:
        kg_db.close()
        if first_build:
            raise RuntimeError(
                f"Failed to {stage} for {db_path}: {exc}. "
                f"Remove incomplete build files ({db_path}, {cache_path}) before retrying."
            ) from exc
        raise
    return kg_db, cached_index













def sample_rule_body_paths_optimized(kg_db, cached_index, selected_rules, selected_as, target_samples=50, max_paths_per_rule=10):
    
    total_sampled_instances = []
    num_rules = len(selected_rules)
    
    if num_rules == 0 or len(selected_as) == 0:
        return total_sampled_instances

    normalized_as = selected_as
    
    
    if target_samples > num_rules:
        allocated_samples = -(-target_samples // num_rules)
    else:
        allocated_samples = 1
    
    
    
    for rule_idx, (rule, r_score) in enumerate(selected_rules):
        sampled_instances = []
        body_relations = rule[1:]  
        
        
        
        if len(body_relations) == 0:
            print("  Empty rule body, skipping")
            continue
        
        
        for A, a_score in normalized_as:
            if len(sampled_instances) >= allocated_samples:
                break
            
            
            paths_found = find_all_rule_body_paths(A, body_relations, cached_index, max_paths_per_rule)
            
            
            
            
            for path_info in paths_found:
                if len(sampled_instances) >= allocated_samples:
                    break
                
                end_entity = path_info['end_entity']
                path = path_info['path']
                
                instance = {
                    'start_entity': A,
                    'end_entity': end_entity,
                    'rule_body': body_relations,
                    'path': path,
                    'rule': rule,
                    'score': a_score + r_score,
                    'path_length': len(path) - 1,
                    'relations_used': body_relations
                }
                sampled_instances.append(instance)
                
                
            
        
        
        
        
        total_sampled_instances.extend(sampled_instances)
    
    
    return total_sampled_instances



def find_all_rule_body_paths(start_entity, body_relations, cached_index, max_paths=10):
    
    if len(body_relations) == 0:
        return [{'end_entity': start_entity, 'path': [start_entity]}]
    
    
    
    queue = [(start_entity, 0, [start_entity])]
    all_paths = []
    
    while queue and len(all_paths) < max_paths:
        current_entity, used_relations, current_path = queue.pop(0)
        
        
        if used_relations == len(body_relations):
            all_paths.append({
                'end_entity': current_entity,
                'path': current_path
            })
            continue
        
        
        if used_relations < len(body_relations):
            next_relation = body_relations[used_relations]
            next_entities = cached_index.get_tails(current_entity, next_relation)
            
            for next_entity in next_entities:
                new_path = current_path + [next_entity]
                queue.append((next_entity, used_relations + 1, new_path))
    
    return all_paths




def add_new_facts(kg_db, cached_index, new_facts):
    
    kg_db.add_facts(new_facts)
    cached_index.update_index(new_facts)



def verify_and_construct_path_optimized(start, end, relations, cached_index):
    
    if len(relations) == 0:
        if start == end:
            return True, [start]
        else:
            return False, None
    
    def dfs_find_first_path(current, target, remaining_rels, current_path):
        
        if len(remaining_rels) == 0:
            if current == target:
                return True, current_path
            else:
                return False, None
        
        rel = remaining_rels[0]
        next_entities = cached_index.get_tails(current, rel)
        
        for next_entity in next_entities:
            new_path = current_path + [next_entity]
            found, path = dfs_find_first_path(next_entity, target, remaining_rels[1:], new_path)
            if found:
                return True, path
        
        return False, None
    
    return dfs_find_first_path(start, end, relations, [start])




def sample_rule_instances_optimized_v2(kg_db, cached_index, selected_rules, selected_as, target_samples=50):
    
    total_sampled_instances = []
    num_rules = len(selected_rules)
    
    if num_rules == 0 or len(selected_as) == 0:
        return total_sampled_instances

    normalized_as = selected_as
    
    if target_samples > num_rules:
        allocated_samples = -(-target_samples // num_rules)
    else:
        allocated_samples = 1
    
    for rule, r_score in selected_rules:      
        sampled_instances = []
        rel1 = rule[0]
        body_relations = rule[1:]
        
        
        valid_as = []
        for A, a_score in normalized_as:
            N_candidates = cached_index.get_tails(A, rel1)
            if N_candidates:
                valid_as.append((A, a_score, N_candidates))
        
        
        for A, a_score, N_candidates in valid_as:
            if len(sampled_instances) >= allocated_samples:
                break
                
            
            
            
            
            for N in N_candidates:
                
                if len(sampled_instances) >= allocated_samples:
                    break
                    
                
                
                
                path_found, path = verify_and_construct_path_optimized(A, N, body_relations, cached_index)
                
                if path_found and path:
                    instance = {
                        'start_entity': A,
                        'end_entity': N,
                        'direct_relation': rel1,
                        'rule_body': body_relations,
                        'path': path,
                        'rule': rule,
                        'score': a_score + r_score
                    }
                    sampled_instances.append(instance)
                    
                    
                    break
                
        total_sampled_instances.extend(sampled_instances)
    
    return total_sampled_instances



def find_paths_sql_join(kg_db, entity1, entity3, min_len, max_len):
    conn = kg_db.conn
    results = []
    
    if min_len <= 2 <= max_len:
        cursor = conn.execute(
            '''
            SELECT f1.head, f1.relation, f1.tail, f2.relation, f2.tail
            FROM facts f1
            JOIN facts f2 ON f1.tail = f2.head
            WHERE f1.head = ? AND f2.tail = ?
            ''', (entity1, entity3)
        )
        for row in cursor.fetchall():
            results.append({'entities': [row[0], row[2], row[4]], 'relations': [row[1], row[3]]})
    
    if min_len <= 3 <= max_len:
        cursor = conn.execute(
            '''
            SELECT f1.head, f1.relation, f1.tail, f2.relation, f2.tail, f3.relation, f3.tail
            FROM facts f1
            JOIN facts f2 ON f1.tail = f2.head
            JOIN facts f3 ON f2.tail = f3.head
            WHERE f1.head = ? AND f3.tail = ?
            ''', (entity1, entity3)
        )
        for row in cursor.fetchall():
            results.append({'entities': [row[0], row[2], row[4], row[6]], 'relations': [row[1], row[3], row[5]]})
    
    if min_len <= 4 <= max_len:
        cursor = conn.execute(
            '''
            SELECT f1.head, f1.relation, f1.tail, f2.relation, f2.tail, f3.relation, f3.tail, f4.relation, f4.tail
            FROM facts f1
            JOIN facts f2 ON f1.tail = f2.head
            JOIN facts f3 ON f2.tail = f3.head
            JOIN facts f4 ON f3.tail = f4.head
            WHERE f1.head = ? AND f4.tail = ?
            ''', (entity1, entity3)
        )
        for row in cursor.fetchall():
            results.append({'entities': [row[0], row[2], row[4], row[6], row[8]], 'relations': [row[1], row[3], row[5], row[7]]})
    return results



def find_2hop_paths_by_neighbor_intersection(cached_index, entity1, entity3):
    
    
    n1_neighbors = []
    for (h, r), tails in cached_index.head_relation_index.items():
        if h == entity1:
            for t in tails:
                n1_neighbors.append((t, r))
    
    n3_neighbors = []
    for (h, r), tails in cached_index.head_relation_index.items():
        for t in tails:
            if t == entity3:
                n3_neighbors.append((h, r))
    
    n1_set = set([t for t, _ in n1_neighbors])
    n3_set = set([h for h, _ in n3_neighbors])
    middle_nodes = n1_set & n3_set
    
    results = []
    for middle in middle_nodes:
        
        rels1 = [r for t, r in n1_neighbors if t == middle]
        
        rels2 = [r for h, r in n3_neighbors if h == middle]
        for r1 in rels1:
            for r2 in rels2:
                results.append({'entities': [entity1, middle, entity3], 'relations': [r1, r2]})
                
                
                
                
                
                
                
    return results




def find_matching_paths_between_entities(
    kg_db, cached_index, entity1_list, entity3_list, rule_bodies_by_len, rule_body_to_rule, min_len=2, max_len=2, max_paths_per_pair=10000000000, limit = 10, *, exclude_same_endpoints=False
):
    
    
    
    
    
    
    
    
    
    

    if min_len <= 2 <= max_len and hasattr(cached_index, 'head_to_edges') and hasattr(cached_index, 'tail_to_edges'):
        valid_rule_bodies = rule_bodies_by_len.get(2, set())
        results = []

        if not valid_rule_bodies:
            return results

        for entity3 in entity3_list:
            entity3_name = entity3[0]
            incoming_edges = cached_index.tail_to_edges.get(entity3_name, [])
            if not incoming_edges:
                continue

            incoming_by_middle = defaultdict(list)
            for middle, relation2 in incoming_edges:
                incoming_by_middle[middle].append(relation2)

            for entity1 in entity1_list:
                entity1_name = entity1[0]
                if exclude_same_endpoints and entity1_name == entity3_name:
                    continue
                outgoing_edges = cached_index.head_to_edges.get(entity1_name, [])
                if not outgoing_edges:
                    continue

                for middle, relation1 in outgoing_edges:
                    relation2_list = incoming_by_middle.get(middle)
                    if not relation2_list:
                        continue

                    for relation2 in relation2_list:
                        rel_seq = (relation1, relation2)
                        if rel_seq in valid_rule_bodies:
                            results.append({
                                'entity1': entity1,
                                'entity3': entity3,
                                'path': [entity1_name, middle, entity3_name],
                                'relations': rel_seq,
                                'matched_rule': rule_body_to_rule[rel_seq]
                            })
                            if len(results) >= limit:
                                return results

        return results

    results = []
    for entity3 in entity3_list:
        for entity1 in entity1_list:
            
            
            paths = find_paths_sql_join(kg_db, entity1[0], entity3[0], min_len, max_len)
            
            
            
            for path in paths:
                rel_seq = tuple(path['relations'])
                l = len(rel_seq)
                if rel_seq in rule_bodies_by_len[l]:
                    results.append({
                        'entity1': entity1,
                        'entity3': entity3,
                        'path': path['entities'],
                        'relations': rel_seq,
                        'matched_rule': rule_body_to_rule[rel_seq]
                    })
            if len(results) >= limit:
                return results
    return results


def find_all_paths_limited(cached_index, start, end, min_len, max_len, max_paths):
    
    results = []
    queue = [(start, [start], [])]  
    while queue and len(results) < max_paths:
        current, entity_path, rel_path = queue.pop(0)
        if len(rel_path) > max_len:
            continue
        if current == end and min_len <= len(rel_path) <= max_len:
            results.append({'entities': entity_path, 'relations': rel_path})
            continue
        
        for (h, r), tails in cached_index.head_relation_index.items():
            if h == current:
                for t in tails:
                    if t in entity_path:  
                        continue
                    queue.append((t, entity_path + [t], rel_path + [r]))
    print('len(rel_path):', len(rel_path))
    return results
