import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

class KnowledgeModel(nn.Module):
    def __init__(self, model_name='gpt2', vocab_size=None):
        super().__init__()
        # 加载预训练模型作为基础
        self.base_model = GPT2LMHeadModel.from_pretrained(model_name)
        
        # 如果需要扩展词汇表
        if vocab_size and vocab_size > self.base_model.config.vocab_size:
            self.base_model.resize_token_embeddings(vocab_size)
            
        self.config = self.base_model.config

    def forward(self, input_ids, attention_mask=None, labels=None):
        # 调用基础模型的forward方法
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
    
    def generate_text(self, input_ids, max_length=100, temperature=0.7, top_k=50):
        """生成文本的方法"""
        self.eval()
        with torch.no_grad():
            generated = self.base_model.generate(
                input_ids=input_ids,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                do_sample=True,
                pad_token_id=self.config.eos_token_id
            )
        return generated