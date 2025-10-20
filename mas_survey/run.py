"""Main runner for MAS system"""
import os
import json
import csv
import argparse
import yaml
from tqdm import tqdm
from mas_survey.retrieval import HybridRetriever
from mas_survey.llm_client import LLMClient
from mas_survey.agents import MultiAgentSystem


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def load_questions(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    questions = []
    if isinstance(data, dict):
        for q_text, q_data in data.items():
            opts = list(q_data.get('distribution', {}).keys())
            questions.append({'question': q_text, 'options': opts})
    else:
        questions = data
    
    return questions


def save_submission(results, output_file):
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(['question', 'distribution', 'supports'])
        
        for r in results:
            writer.writerow([
                r['question'],
                json.dumps(r['distribution'], separators=(',', ':')),
                json.dumps(r['supports'], separators=(',', ':'))
            ])
    
    print(f"\n✓ Saved: {output_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--api_key', default=None)
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("MULTI-AGENT SURVEY SYSTEM")
    print("="*60)
    
    config = load_config(args.config)
    
    print("\nInitializing...")
    retriever = HybridRetriever(config)
    llm = LLMClient(config)
    mas = MultiAgentSystem(retriever, llm, config)
    
    questions = load_questions(config['data']['dev_questions'])
    print(f"✓ Loaded {len(questions)} questions\n")
    
    print("Processing questions...")
    results = []
    for q in tqdm(questions):
        result = mas.process_question(q['question'], q['options'])
        results.append({
            'question': q['question'],
            'distribution': result['distribution'],
            'supports': result['supports']
        })
    
    save_submission(results, config['output']['submission_file'])
    
    print("\n" + "="*60)
    print("✓ COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()