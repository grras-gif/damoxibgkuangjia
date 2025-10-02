import os
import torch
import argparse
import logging
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import KnowledgeModel
from data import load_tokenizer, get_data_loader

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)

def parse_args():
    parser = argparse.ArgumentParser(description="训练AI大模型")
    parser.add_argument('--data-path', type=str, default='data/train.txt', help='训练数据路径')
    parser.add_argument('--val-path', type=str, default='data/val.txt', help='验证数据路径')
    parser.add_argument('--model-name', type=str, default='gpt2', help='基础模型名称')
    parser.add_argument('--output-dir', type=str, default='models', help='模型保存目录')
    parser.add_argument('--batch-size', type=int, default=8, help='批次大小')
    parser.add_argument('--max-length', type=int, default=512, help='最大序列长度')
    parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--lr', type=float, default=5e-5, help='学习率')
    parser.add_argument('--weight-decay', type=float, default=0.01, help='权重衰减')
    parser.add_argument('--log-step', type=int, default=10, help='日志打印间隔')
    parser.add_argument('--save-step', type=int, default=100, help='模型保存间隔')
    parser.add_argument('--device', type=str, default=None, help='计算设备')
    return parser.parse_args()

def train():
    args = parse_args()
    
    # 设置设备
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"使用设备: {device}")
    
    # 创建输出目录
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{run_id}")
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"模型将保存到: {output_dir}")
    
    # 加载分词器
    logging.info(f"加载分词器: {args.model_name}")
    tokenizer = load_tokenizer(args.model_name)
    
    # 加载数据
    logging.info(f"加载训练数据: {args.data_path}")
    train_loader = get_data_loader(
        args.data_path,
        tokenizer,
        batch_size=args.batch_size,
        max_length=args.max_length,
        shuffle=True
    )
    
    # 加载验证数据（如果存在）
    val_loader = None
    if os.path.exists(args.val_path):
        logging.info(f"加载验证数据: {args.val_path}")
        val_loader = get_data_loader(
            args.val_path,
            tokenizer,
            batch_size=args.batch_size,
            max_length=args.max_length,
            shuffle=False
        )
    
    # 初始化模型
    logging.info(f"初始化模型: {args.model_name}")
    model = KnowledgeModel(args.model_name, vocab_size=len(tokenizer))
    model.to(device)
    
    # 优化器和学习率调度器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', patience=2, factor=0.5
    )
    
    # 记录损失
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    # 开始训练
    logging.info("开始训练...")
    for epoch in range(args.epochs):
        model.train()
        total_train_loss = 0
        
        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")):
            # 准备数据
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # 清零梯度
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_train_loss += loss.item()
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            # 打印日志
            if (step + 1) % args.log_step == 0:
                avg_loss = total_train_loss / (step + 1)
                logging.info(f"Epoch {epoch+1}, Step {step+1}, Loss: {avg_loss:.4f}")
            
            # 保存模型
            if (step + 1) % args.save_step == 0:
                interim_save_path = os.path.join(output_dir, f"interim_model_epoch{epoch+1}_step{step+1}.pt")
                torch.save({
                    'epoch': epoch,
                    'step': step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                }, interim_save_path)
                logging.info(f"已保存中间模型到: {interim_save_path}")
        
        # 计算 epoch 的平均训练损失
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        logging.info(f"Epoch {epoch+1} 平均训练损失: {avg_train_loss:.4f}")
        
        # 验证
        if val_loader:
            model.eval()
            total_val_loss = 0
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="验证中"):
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['labels'].to(device)
                    
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    
                    total_val_loss += outputs.loss.item()
            
            avg_val_loss = total_val_loss / len(val_loader)
            val_losses.append(avg_val_loss)
            logging.info(f"Epoch {epoch+1} 平均验证损失: {avg_val_loss:.4f}")
            
            # 学习率调度
            scheduler.step(avg_val_loss)
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_path = os.path.join(output_dir, "best_model.pt")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': best_val_loss,
                }, best_model_path)
                logging.info(f"已保存最佳模型到: {best_model_path}")
        
        # 保存每个 epoch 的模型
        epoch_model_path = os.path.join(output_dir, f"model_epoch{epoch+1}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_train_loss,
        }, epoch_model_path)
        logging.info(f"已保存 Epoch {epoch+1} 模型到: {epoch_model_path}")
    
    # 保存最终模型
    final_model_path = os.path.join(output_dir, "final_model.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_train_loss,
    }, final_model_path)
    logging.info(f"训练完成，最终模型已保存到: {final_model_path}")
    
    # 保存分词器
    tokenizer.save_pretrained(output_dir)
    logging.info(f"分词器已保存到: {output_dir}")
    
    # 绘制损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='训练损失')
    if val_losses:
        plt.plot(val_losses, label='验证损失')
    plt.title('训练过程中的损失变化')
    plt.xlabel('Epoch')
    plt.ylabel('损失值')
    plt.legend()
    loss_plot_path = os.path.join(output_dir, 'loss_curve.png')
    plt.savefig(loss_plot_path)
    logging.info(f"损失曲线已保存到: {loss_plot_path}")

if __name__ == "__main__":
    train()