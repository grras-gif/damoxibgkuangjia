import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from tqdm import tqdm

class KnowledgeDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_and_preprocess(file_path)
        
    def _load_and_preprocess(self, file_path):
        """加载并预处理数据"""
        processed_data = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in tqdm(lines, desc="预处理数据"):
            line = line.strip()
            if not line:
                continue
                
            # 编码文本
            encoding = self.tokenizer(
                line,
                truncation=True,
                max_length=self.max_length,
                padding='max_length',
                return_tensors='pt'
            )
            
            input_ids = encoding['input_ids'].squeeze()
            attention_mask = encoding['attention_mask'].squeeze()
            
            processed_data.append({
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': input_ids.clone()  # 语言建模任务中输入即标签
            })
            
        return processed_data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def get_data_loader(file_path, tokenizer, batch_size=8, max_length=512, shuffle=True):
    """创建数据加载器"""
    dataset = KnowledgeDataset(file_path, tokenizer, max_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=True if torch.cuda.is_available() else False
    )

def load_tokenizer(model_name='gpt2'):
    """加载或创建分词器"""
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    # 设置padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer