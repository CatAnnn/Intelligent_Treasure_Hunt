# 包括数据加载、预处理直至训练的完整流程
import torch
from torch import nn,optim      # 引入神经网络和优化器
from torch.utils.data import DataLoader     # 引入数据加载器

from tqdm import tqdm     # 引入进度条工具
from common.utils import *     # 引入自定义工具函数
from denoising_config import *     # 引入自定义配置
from denoising_data import create_dataset     # 引入自定义数据集创建函数
from denoising_model import ConvDenoiser     # 引入自定义模型
from denoising_engine import *     # 引入自定义训练引擎

# 训练主程序
if __name__ == "__main__":
    # 准备操作
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # 定义设备，优先使用GPU
    seed_everything(SEED)     # 设置随机种子，保证结果可复现

    # 1. 创建数据集并划分
    train_dataset,val_dataset = create_dataset()
    print(len(train_dataset),len(val_dataset))  # 输出训练集和验证集的样本数量，检查划分是否正确
    print("=============1. 数据集创建完成=============")

    # 2. 定义数据加载器
    train_loader = DataLoader(train_dataset,batch_size=TRAIN_BATCH_SIZE,shuffle=True,drop_last=True)
    val_loader = DataLoader(val_dataset,batch_size=VAL_BATCH_SIZE)
    print("=============2. 数据加载器创建完成=============")

    # 3. 定义模型、损失函数和优化器
    denoiser = ConvDenoiser()   # 创建模型实例
    denoiser.to(device)     # 将模型加载到设备上
    loss = nn.MSELoss()     # 定义均方误差损失函数
    optimizer = optim.AdamW(denoiser.parameters(),lr=LEARNING_RATE)   # 定义AdamW优化器
    print("=============3. 模型创建完成=============")

    # 4. 训练模型(看验证误差，若验证误差最小，则进行保存最优模型)
    # 定义最小验证误差，用于判断是否保存模型
    min_val_loss = float("inf")     # 初始化设置为最大数，最小验证误差为无穷大
    for epoch in tqdm(range(EPOCHS)):
        # 调用一个轮次的训练
        train_loss = train_epoch(denoiser, train_loader, loss, optimizer, device)
        print(f"Epoch{epoch+1}/{EPOCHS}, Train Loss: {train_loss:.6f}")
        # 调用一次验证
        val_loss = test_epoch(denoiser, val_loader, loss, device)
        print(f"Epoch {epoch+1}/{EPOCHS}, Val Loss: {val_loss:.6f}")

        # 判断如果验证损失创新低，就保存当前模型参数
        if val_loss < min_val_loss:
            print("验证损失减少，就保存模型...")
            torch.save(denoiser.state_dict(),DENOISE_MODEL_NAME)   # 保存模型参数到指定文件
            min_val_loss = val_loss   # 更新最小验证误差为当前验证误差
        else:
            print("验证损失没有减少，不保存模型...")
    print("=============4. 模型训练完成=============")
    print("最终验证损失为：", min_val_loss)
