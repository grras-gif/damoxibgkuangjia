import os
import torch
import argparse
from model import KnowledgeModel
from data import load_tokenizer

def parse_args():
    parser = argparse.ArgumentParser(description="使用训练好的模型生成文本")
    parser.add_argument('--model-path', type=str, required=True, help='模型文件路径')
    parser.add_argument('--prompt', type=str, default="人工智能是", help='生成文本的提示词')
    parser.add_argument('--max-length', type=int, default=100, help='生成文本的最大长度')
    parser.add_argument('--temperature', type=float, default=0.7, help='生成温度，值越小越确定')
    parser.add_argument('--top-k', type=int, default=50, help='top-k采样参数')
    parser.add_argument('--device', type=str, default=None, help='计算设备')
    return parser.parse_args()

def generate_text():
    args = parse_args()
    
    # 设置设备
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 获取模型目录（假设模型和分词器在同一目录）
    model_dir = os.path.dirname(args.model_path)
    
    # 加载分词器
    print(f"加载分词器...")
    tokenizer = load_tokenizer(model_dir)  # 从保存的目录加载
    
    # 加载模型
    print(f"加载模型: {args.model_path}")
    model = KnowledgeModel(model_dir)  # 使用基础模型配置
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # 处理输入
    inputs = tokenizer(
        args.prompt,
        return_tensors='pt',
        truncation=True
    ).to(device)
    
    # 生成文本
    print("生成文本中...")
    generated_ids = model.generate_text(
        input_ids=inputs['input_ids'],
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k
    )
    
    # 解码并输出结果
    generated_text = tokenizer.decode(
        generated_ids[0],
        skip_special_tokens=True
    )
    
    print("\n生成结果:")
    print("=" * 50)
    print(generated_text)
    print("=" * 50)

if __name__ == "__main__":
    generate_text()