"""LLM client for local models"""
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class LLMClient:
    def __init__(self, config):
        self.config = config
        self.provider = config['models']['llm_provider']
        model_name = config['models']['llm_model']
        self.max_tokens = config['models']['max_tokens']
        self.temperature = config['models']['temperature']
        
        # Initialize to None
        self.model = None
        self.tokenizer = None
        
        if self.provider == 'none':
            print("⚠ LLM disabled - using uniform distributions")
        elif self.provider == 'local':
            print(f"Loading model: {model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                low_cpu_mem_usage=True
            )
            self.model = self.model.to('cpu') # type: ignore
            print("✓ Model loaded")
    
    def generate(self, prompt, max_tokens=None):
        if self.provider == 'none' or self.model is None:
            return ""  # Return empty for uniform distribution
            
        max_tokens = max_tokens or self.max_tokens
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048) # type: ignore
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id # type: ignore
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True) # type: ignore
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
        
        return response