import torch
from torch import nn, optim
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split

from tqdm import tqdm

from common.utils import *
from similarity_config import *
from similarity_data import create_dataset
from similarity_model import ConvEncoder, ConvDecoder
from similarity_engine import *

# 训练主流程
if __name__ =="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设置设备为GPU（如果可用）或CPU
    seed_everything(SEED)  # 设置随机种子，确保结果可复现

    # 1. 创建数据集并划分
    dataset,train_dataset,test_dataset = create_dataset()		  # 创建完整数据集、训练集和测试集
    print("=============1. 数据集创建完成=============")

    # 2. 定义数据加载器
    train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True,drop_last=True)  # 创建训练数据加载器，设置批次大小和是否打乱数据
    val_loader = DataLoader(test_dataset, batch_size=VAL_BATCH_SIZE)  # 创建验证数据加载器，设置批次大小和是否打乱数据
    full_loader = DataLoader(dataset, batch_size=FULL_BATCH_SIZE,shuffle=False)  # 创建全量数据加载器，设置批次大小和是否打乱数据
    print("=============2. 数据加载器定义完成=============")

    # 3. 定义模型、损失函数和优化器
    encoder = ConvEncoder()
    decoder = ConvDecoder()
    encoder.to(device)  # 将编码器模型移动到指定设备
    decoder.to(device)  # 将解码器模型移动到指定设备
    # 损失函数:MSE
    loss = nn.MSELoss()  # 定义均方误差损失函数，适用于回归问题
    # 优化器:AdamW
    params = list(encoder.parameters()) + list(decoder.parameters())  # 将编码器和解码器的参数合并到一个列表中
    optimizer = optim.AdamW(params, lr=LEARNING_RATE)  # 创建AdamW优化器，传入模型参数和学习率
    print("=============3. 模型创建完成=============")

    # 4. 训练模型
    # 定义最小验证误差，用于判断是否保存最佳模型
    min_val_loss = float('inf')  # 初始化最小验证损失为正无穷大
    for epoch in tqdm(range(EPOCHS)):
        # 执行一轮训练
        train_loss = train_epoch(encoder,decoder,train_loader,loss,optimizer,device)  # 调用训练函数，传入编码器、解码器、训练数据加载器、损失函数、优化器和设备
        print(f"Epoch {epoch+1}/{EPOCHS}, Train Loss: {train_loss:.6f}")  # 输出当前轮次的训练损失值
        # 执行一次验证过程
        val_loss = test_epoch(encoder,decoder,val_loader,loss,device)  # 调用测试函数，传入编码器、解码器、验证数据加载器、损失函数和设备
        print(f"Epoch {epoch+1}/{EPOCHS}, Validation Loss: {val_loss:.6f}")

        # 模型保存逻辑
        if val_loss < min_val_loss:
            print("验证损失减小，保存模型...")
            torch.save(encoder.state_dict(), ENCODER_MODEL_NAME)  # 保存编码器模型参数
            torch.save(decoder.state_dict(), DECODER_MODEL_NAME)  # 保存解码器模型参数
            min_val_loss = val_loss
        else:
            print("验证损失未减小，不保存模型。")

    print("=============4. 模型训练完成=============")
    print("最终验证损失为：", min_val_loss)

    # 5. 生成图像嵌入矩阵
    # 5.1 从文件加载最优模型(编码器)
    encoder_state_dict = torch.load(ENCODER_MODEL_NAME)  # 加载保存的编码器模型参数
    encoder.load_state_dict(encoder_state_dict)  # 将加载的参数赋值给编码器模型

    # 5.2 生成嵌入矩阵
    embeddings = create_embeddings(encoder,full_loader,device)  # 调用函数生成图像嵌入矩阵，传入编码器、全量数据加载器和设备

    # 5.3 保存到文件(向量数据库，如Chroma)
    np.save(EMBEDDING_NAME, embeddings)

    print("嵌入矩阵形状:", embeddings.shape)  # 输出生成的嵌入矩阵的形状
    print("=============5. 嵌入矩阵生成完成=============")