import torch
import numpy as np
import matplotlib.pyplot as plt

from similarity_config import *
from similarity_data import create_dataset
from similarity_model import ConvEncoder    # 编码器模型
from similarity_engine import compute_similar_images    # 计算相似图像的函数

# 测试主流程
if __name__ =="__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设置设备为GPU（如果可用）或CPU

    # 1. 创建数据集，从测试集中取一个数据
    dataset,train_dataset,test_dataset = create_dataset()  # 创建完整数据集、训练集和测试集
    image,_ = test_dataset[0]  # 从测试集中取出一个图像数据
    image = image.unsqueeze(0)  # 将图像数据添加一个批次维度，变成(1, C, H, W)
    print(image.shape)  # 输出图像数据的形状，检查是否正确

    # 2.加载模型
    loaded_encoder = ConvEncoder()  # 创建编码器模型实例
    # 从文件加载参数字典
    state_dict = torch.load(ENCODER_MODEL_NAME,map_location=device)  # 加载保存的编码器模型参数
    # 加载参数
    loaded_encoder.load_state_dict(state_dict)  # 将加载的参数赋值给编码器模型
    loaded_encoder.to(device)  # 将编码器模型移动到指定设备

    # 3. 加载图像嵌入矩阵
    embeddings = np.load(EMBEDDING_NAME)  # 从文件加载图像嵌入矩阵

    # 4. 计算得到相似图片索引列表
    num_similar = 5  # 设置要返回的相似图片数量
    similar_image_indices = compute_similar_images(loaded_encoder,image,num_images=num_similar,embeddings=embeddings,device=device)  # 调用函数计算相似图片索引列表
    print(similar_image_indices)  # 输出相似图片的索引列表

    # 5.画图
    fig,axes = plt.subplots(2,5,figsize=(25,4)) # 创建一个2行5列的子图，设置图像大小
    # 输入图片
    image = image.squeeze(0).permute(1,2,0).cpu().numpy()  # 将图像数据从(1, C, H, W)转换为(H, W, C)，并移回CPU，转换为NumPy数组
    axes[0,2].imshow(image) # 在第1行第3列的子图上显示输入图像
    # 相似图片
    for i in range(num_similar):
        # 取当前图片的索引号
        index = similar_image_indices[0][i]  # 获取相似图片的索引
        # 从数据集中取出对应索引的图片数据
        img,_ = dataset[index]
        # 转换
        img = img.permute(1,2,0).numpy()  # 将图像数据从(C, H, W)转换为(H, W, C)，并转换为NumPy数组
        # 画图
        axes[1,i].imshow(img)

    for ax in axes.flat:    # flat 是 matplotlib 子图数组（axes）的扁平化属性：
        ax.axis('off')  # 关闭所有子图的坐标轴显示

    plt.show()  # 显示绘制的图像
"""
flat 是 matplotlib 子图数组（axes）的扁平化属性：
把多维的子图数组（比如 2 行 3 列的子图数组 axes）“压平” 成一维迭代器；
不用写嵌套循环（比如先遍历行、再遍历列），直接用一个 for 循环就能遍历所有子图。
"""