__all__ = ["create_dataset"]   # 定义模块的公开接口，指定了当使用 from similarity_data import * 时，哪些函数或变量会被导入

import os
import torch
from PIL import Image
from torch.utils.data import Dataset,random_split   # 数据集和随机划分
import torchvision.transforms as T   # 图像转换预处理

from similarity_config import *   # 引入自定义配置
from common.utils import sorted_alphanum        # 引入自定义的字母-数字排序函数

# 自定义图像数据集类
class ImageDataset(Dataset):
    # 初始化
    def __init__(self,main_dir,transform=None):
        self.main_dir = main_dir    # 主目录路径
        self.transform = transform  # 图像预处理变换
        self.imgs = sorted_alphanum(os.listdir(main_dir))  # 获取目录下的图像文件，并按字母-数字排序

    # 实现__len__方法，返回数据集大小
    def __len__(self):
        return len(self.imgs)

    # 实现__getitem__方法，返回指定索引的图像数据
    def __getitem__(self,idx):
        # 1. 根据索引号，找到文件名，拼接图片完整路径
        img_path = os.path.join(self.main_dir,self.imgs[idx])   # 拼接图像文件的完整路径
        # 2. 加载图像，转换为RGB图像
        image = Image.open(img_path).convert("RGB")
        # 3. 做转换，得到张量
        if self.transform is not None:
            tensor_image = self.transform(image)
        else:
            raise ValueError("transform 参数不能为 None！")
        return tensor_image,tensor_image    # 返回(输入图像，原图像)

# 自定义创建数据集函数
def create_dataset():
    # 定义转换操作
    transform = T.Compose([
        T.Resize((IMG_H, IMG_W)),  # 调整图像大小为指定的高度和宽度
        T.ToTensor()               # 将图像转换为张量，并将像素值缩放到 [0, 1] 范围内
    ])
    # 定义数据集对象实例
    dataset = ImageDataset(IMG_PATH, transform)  # 创建图像数据集实例，传入主目录路径和转换操作
    # 划分训练集和测试集(验证集)
    train_dataset, test_dataset = random_split(dataset, [TRAIN_RATIO,TEST_RATIO])

    return dataset,train_dataset,test_dataset   # 返回完整数据集、训练集和测试集

# 测试
if __name__ =="__main__":
    dataset,train_dataset,test_dataset = create_dataset()
    print(len(dataset))  # 输出完整数据集的大小
    print(len(train_dataset))  # 输出训练集的大小
    print(len(test_dataset))  # 输出测试集的大小