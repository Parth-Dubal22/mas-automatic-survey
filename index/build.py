"""Build search indices - BM25 sparse and FAISS dense"""
import os
import json
import argparse
import numpy as np
from whoosh import index
from whoosh.fields import Schema, TEXT, ID
import faiss
from tqdm import tqdm
import yaml

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_sparse_index(documents, index_dir):
    print("\n" + "="*60)
    print("BUILDING SPARSE (BM25) INDEX")
    print("="*60)
    
    schema = Schema(
        doc_id=ID(stored=True, unique=True),
        text=TEXT(stored=True)
    )
    
    os.makedirs(index_dir, exist_ok=True)
    ix = index.create_in(index_dir, schema)
    writer = ix.writer()
    
    for doc in tqdm(documents, desc="Indexing"):
        combined = f"{doc.get('title', '')} {doc.get('text', '')}"
        writer.add_document(
            doc_id=str(doc['id']),
            text=combined
        )
    
    writer.commit()
    print(f"✓ Indexed {len(documents)} documents")
    return ix


def build_dense_index(embeddings_file, index_file):
    print("\n" + "="*60)
    print("BUILDING DENSE (FAISS) INDEX")
    print("="*60)
    
    try:
        data = np.load(embeddings_file)
        embeddings = data['embeddings'] if 'embeddings' in data else data[list(data.keys())[0]]
        doc_ids = data['doc_ids'] if 'doc_ids' in data else None
        
        print(f"Loaded {len(embeddings)} embeddings")
        
        dimension = embeddings.shape[1]
        index_faiss = faiss.IndexFlatL2(dimension)
        index_faiss.add(embeddings.astype('float32'))
        
        os.makedirs(os.path.dirname(index_file), exist_ok=True)
        faiss.write_index(index_faiss, index_file)
        
        if doc_ids is not None:
            np.save(index_file.replace('.index', '_ids.npy'), doc_ids)
        
        print(f"✓ Dense index saved")
        return index_faiss
    except Exception as e:
        print(f"⚠ Dense index error: {e}")
        print("Continuing with sparse-only")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='config.yaml path')
    parser.add_argument('--api_key', default=None, help='API key (unused)')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    print("\nLoading documents...")
    documents = []
    with open(config['data']['documents'], 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading"):
            if line.strip():
                documents.append(json.loads(line))
    
    print(f"✓ Loaded {len(documents)} documents")
    
    build_sparse_index(documents, config['index']['sparse_dir'])
    
    if os.path.exists(config['data']['embeddings']):
        build_dense_index(config['data']['embeddings'], config['index']['dense_file'])
    
    print("\n" + "="*60)
    print("✓ INDEX BUILDING COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()