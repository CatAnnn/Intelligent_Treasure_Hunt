#  测试
from typing import Any  # 导入typing模块中的Any类型，用于类型注解
import torch
from torch.utils.data import DataLoader
from denoising_config import *
from denoising_data import create_dataset
from denoising_model import ConvDenoiser
from denoising_engine import test_epoch

import matplotlib.pyplot as plt

# 提取一批测试数据，推理测试并对比画图
def test(model,test_loader,device):
    model.to(device)     # 将模型加载到设备上
    model.eval()   # 开启验证模式
    # 1. 从测试集中获取一个批次的数据
    data_iter = iter(test_loader)   # 创建测试数据迭代器
    noisy_images, images = next(data_iter)   # 获取一个批次的噪声图像和原始图像
    print("输入和目标图像形状：",noisy_images.shape, images.shape)   # 输出输入和目标图像的形状，检查是否正确

    # 2. 前向传播，推理测试
    with torch.no_grad():
        noisy_images = noisy_images.to(device)
        outputs = model(noisy_images)   # 模型推理得到去噪图像
        print("输出去噪图像形状：", outputs.shape)   # 输出去噪图像的形状，检查是否正确

    # 3. 转换图像数据，准备画图
    noisy_images = noisy_images.permute(0, 2, 3, 1).cpu().numpy()   # 转换为 (批次大小, 高, 宽, 通道数)，并移动到 CPU 上
    outputs = outputs.permute(0, 2, 3, 1).cpu().numpy()   # 转换为 (批次大小, 高, 宽, 通道数)，并移动到 CPU 上
    original_images = images.permute(0, 2, 3, 1).cpu().numpy()   # 转换为 (批次大小, 高, 宽, 通道数)，并移动到 CPU 上

    # 4. 画图显示
    fig,axes = plt.subplots(3,10,figsize=(25,4),sharex=True,sharey=True)   # 创建一个 3 行 10 列的子图，设置共享 x 和 y 轴
    # 遍历每个字图，绘制对应图像
    for imgs,ax_row in zip([noisy_images, outputs, original_images], axes):
        for img, ax in zip(imgs, ax_row):
            ax.imshow(img)   # 显示图像
            ax.axis("off")   # 关闭坐标轴显示
    plt.show()   # 显示所有图像

# 测试主流程
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 创建数据集并划分
    train_dataset, test_dataset = create_dataset()
    print("=============1. 数据集创建完成=============")

    # 2. 定义数据加载器
    test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE)
    print("============2. 数据加载器创建完成============")

    # 3. 定义模型，并从文件加载模型参数
    loaded_denoiser = ConvDenoiser()
    # 加载参数字典
    model_state_dict = torch.load(DENOISE_MODEL_NAME, map_location=device)
    loaded_denoiser.load_state_dict(model_state_dict)
    print("==============3. 模型加载完成 ==============")

    # 4. 测试
    print("==============4. 测试结果如下 ==============")
    test(loaded_denoiser, test_loader, device)

    test_loss = test_epoch( loaded_denoiser, test_loader, loss = torch.nn.MSELoss(), device=device)
    print("测试集平均误差：", test_loss)