import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from classification_config import *
from classification_data import create_dataset
from classification_model import Classifier
from classification_engine import test_epoch

# 定义测试函数
def test(model,test_loader,device):
    model.eval()
    model.to(device)

    # 1. 获取测试集的一个批次数据
    data_iter = iter(test_loader) # 创建一个迭代器
    images,labels = next(data_iter) # 获取一个批次的数据

    # 2. 前向传播，推理测试
    with torch.no_grad():
        images = images.to(device)
        outputs = model(images)
        print("输出预测标签形状为：", outputs.shape) # 输出预测标签形状

    # 3. 数据转换，为画图显示做准备
    images = images.permute(0,2,3,1).cpu().numpy() # 将图像数据从 (B,C,H,W) 转换为 (B,H,W,C)，并移动到CPU上
    # 得到预测标签
    preds = outputs.argmax(dim=1).cpu().numpy() # 获取预测标签，提取最大值的索引，并移动到CPU上

    # 4. 画图和打印输出
    fig,axes = plt.subplots(1,10,figsize=(25,4),sharex=True,sharey=True) # 创建一个包含10个子图的图形
    for i in range(10):
        # 画图
        axes[i].imshow(images[i]) # 显示图像
        axes[i].axis("off")
        # 打印真是标签
        print(f"{i+1}-label:{labels[i]}")
        # 打印预测标签
        class_pred = classification_names[preds[i]] # 获取预测标签的中文名称
        print(f"{i+1}-pred:{preds[i]},预测分类:{class_pred}")
        print()
    plt.show()

# 测试主流程
if __name__ =="__main__":
    device =torch.device("cuda" if torch.cuda.is_available() else "cpu") # 设置设备为GPU（如果可用）或CPU

    # 1. 创建数据集
    train_dataset,test_dataset = create_dataset()
    print(len(train_dataset),len(test_dataset))
    print("=============1. 数据集创建完成=============")

    # 2. 定义测试集数据集加载器
    test_loader = DataLoader(test_dataset, VAL_BATCH_SIZE, shuffle=False,drop_last=False)
    print("============2. 数据加载器创建完成============")

    # 3. 定义模型并从文件中加载训练好的参数
    loaded_classifier = Classifier()
    # 加载参数字典
    model_state_dict = torch.load(CLASSIFIER_MODEL_NAME,map_location=device)    #map_location=device 用于加载 PyTorch 模型 / 张量时指定目标设备；
    loaded_classifier.load_state_dict(model_state_dict)  # 将加载的参数字典应用到模型中
    print("=============3. 模型加载完成=============")

    # 4. 测试
    print("=============4. 测试结果如下=============")
    test(loaded_classifier,test_loader,device)

    test_loss,test_acc = test_epoch(loaded_classifier,test_loader,nn.CrossEntropyLoss(),device)
    print(f"测试集平均误差:{test_loss:.6f}")
    print(f"测试集分类准确率:{test_acc:.6f}")