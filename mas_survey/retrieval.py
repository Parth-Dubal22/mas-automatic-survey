"""Hybrid retrieval system"""
import os
import json
import numpy as np
from whoosh import index
from whoosh.qparser import QueryParser
import faiss
from collections import defaultdict


class HybridRetriever:
    def __init__(self, config):
        self.config = config
        self.k_sparse = config['retrieval']['k_sparse']
        self.k_dense = config['retrieval']['k_dense']
        self.k_final = config['retrieval']['k_final']
        
        # Load sparse index
        sparse_dir = config['index']['sparse_dir']
        self.sparse_index = index.open_dir(sparse_dir)
        self.sparse_searcher = self.sparse_index.searcher()
        print("✓ Sparse index loaded")
        
        # Load dense index if available
        dense_file = config['index']['dense_file']
        if os.path.exists(dense_file):
            self.dense_index = faiss.read_index(dense_file)
            ids_file = dense_file.replace('.index', '_ids.npy')
            self.dense_doc_ids = np.load(ids_file) if os.path.exists(ids_file) else None
            print("✓ Dense index loaded")
        else:
            self.dense_index = None
            self.dense_doc_ids = None
            print("⚠ Dense index not available")
        
        # Load documents
        self.documents = {}
        with open(config['data']['documents'], 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    doc = json.loads(line)
                    self.documents[str(doc['id'])] = doc
        print(f"✓ Loaded {len(self.documents)} documents")
    
    def retrieve(self, query_text):
        # Sparse retrieval
        parser = QueryParser("text", schema=self.sparse_index.schema)
        query = parser.parse(query_text)
        results = self.sparse_searcher.search(query, limit=self.k_sparse)
        sparse_ids = [r['doc_id'] for r in results]
        
        # Combine and rank
        scores = defaultdict(float)
        for rank, doc_id in enumerate(sparse_ids):
            scores[doc_id] += 1.0 / (rank + 60)
        
        ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return ranked[:self.k_final]
    
    def get_document(self, doc_id):
        return self.documents.get(str(doc_id))