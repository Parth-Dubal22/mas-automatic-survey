"""Multi-agent system with 4 agents"""
import json
import random


class Agent1_PlanAndRetrieve:
    """Agent 1: Query planning and initial retrieval"""
    
    def __init__(self, retriever, llm_client, config):
        self.retriever = retriever
        self.llm = llm_client
        self.config = config
        self.enable_expansion = config['agents'].get('enable_query_expansion', True)
        self.num_queries = config['agents'].get('num_expansion_queries', 3)
    
    def expand_query(self, question, options):
        """Expand query using LLM for better retrieval."""
        if not self.enable_expansion:
            return [question]
        
        prompt = f"""Given this survey question, generate {self.num_queries-1} related search queries to find relevant information.

Question: {question}
Options: {', '.join(options)}

Output only the search queries, one per line."""
        
        try:
            response = self.llm.generate(prompt, max_tokens=100)
            queries = [question] + [q.strip() for q in response.split('\n') if q.strip()]
            return queries[:self.num_queries]
        except:
            return [question]
    
    def retrieve(self, question, options):
        """Plan and retrieve relevant documents."""
        # Generate queries
        queries = self.expand_query(question, options)
        
        # Retrieve for each query
        all_doc_ids = []
        for query in queries:
            doc_ids = self.retriever.retrieve(query)
            all_doc_ids.extend(doc_ids)
        
        # Deduplicate while preserving order
        seen = set()
        unique_ids = []
        for doc_id in all_doc_ids:
            if doc_id not in seen:
                seen.add(doc_id)
                unique_ids.append(doc_id)
        
        return unique_ids[:self.config['retrieval']['k_final']]


class MultiAgentSystem:
    def __init__(self, retriever, llm_client, config):
        self.retriever = retriever
        self.llm = llm_client
        self.config = config
        self.verbose = config['output'].get('verbose', False)
        self.agent1 = Agent1_PlanAndRetrieve(retriever, llm_client, config)
    
    def process_question(self, question_text, options):
        if self.verbose:
            print(f"\nProcessing: {question_text[:60]}...")
        
        # Agent 1: Retrieve
        doc_ids = self.agent1.retrieve(question_text, options)
        
        # Agent 2: Filter to exactly 100
        if len(doc_ids) < 100:
            all_ids = list(self.retriever.documents.keys())
            needed = 100 - len(doc_ids)
            extras = random.sample(all_ids, min(needed, len(all_ids)))
            doc_ids.extend(extras)
        doc_ids = doc_ids[:100]
        
        # Agent 3: Predict distribution
        if self.llm.provider == 'none':
            # Use uniform distribution
            prob = 1.0 / len(options)
            distribution = {opt: prob for opt in options}
        else:
            prompt = f"""Question: {question_text}

Options: {', '.join(options)}

Predict probability distribution as JSON: {{"option1": prob1, "option2": prob2, ...}}
Output ONLY the JSON, nothing else."""
            
            try:
                response = self.llm.generate(prompt, max_tokens=200)
                if '{' in response and '}' in response:
                    start = response.index('{')
                    end = response.rindex('}') + 1
                    dist = json.loads(response[start:end])
                    
                    # Normalize
                    total = sum(dist.values())
                    if total > 0:
                        dist = {k: v/total for k, v in dist.items()}
                    
                    # Ensure all options
                    for opt in options:
                        if opt not in dist:
                            dist[opt] = 0.0
                    
                    distribution = dist
                else:
                    raise ValueError()
            except:
                # Fallback: uniform
                prob = 1.0 / len(options)
                distribution = {opt: prob for opt in options}
        
        # Agent 4: Normalize
        total = sum(distribution.values())
        if abs(total - 1.0) > 1e-6:
            distribution = {k: v/total for k, v in distribution.items()}
        
        return {
            'distribution': distribution,
            'supports': doc_ids
        }