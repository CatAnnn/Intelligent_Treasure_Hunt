__all__ = ["train_epoch","test_epoch"]

# train_loader 是 PyTorch 的数据加载器，len() 会返回它包含的批次数量（比如训练集有 1000 样本、batch_size=32，则 len(train_loader)=32）
import torch

# 定义一个轮次epoch训练的函数
def train_epoch(model,train_loader,loss,optimizer,device):
    model.train()   # 设置模型为训练模式
    total_loss = 0  # 记录累计训练损失

    for input,target in train_loader:    # 遍历训练数据加载器
        input, target = input.to(device), target.to(device)   # 将输入和目标数据移动到指定设备（CPU或GPU）
        # 1. 前向传播
        output = model(input)
        # 2. 计算损失
        loss_value = loss(output,target)
        # 3. 反向传播
        loss_value.backward()
        # 4. 更新参数
        optimizer.step()
        # 5. 梯度清零
        optimizer.zero_grad()

        # 累加当前轮次平均损失        从只包含单个数值的标量张量中，提取出对应的 Python 原生数值（int/float 类型），而非保留张量类型。
        total_loss +=loss_value.item()  # 将当前批次的损失值（标量）添加到累计损失中
    # 返回本轮次训练平均损失(平均批次损失)
    return total_loss / len(train_loader)   # “所有批次的损失总和” 除以 “批次数量”
    # len(train_loader)表示整个训练数据集被拆分成了多少个批次
# total_loss 最终是所有批次的损失值之和
# train_loader.dataset：可直接获取背后的原始数据集，而train_loader本身是一个迭代器，无法直接获取数据集的长度。


# 定义一次测试(验证)的函数，返回评价指标(损失值)
def test_epoch(model,test_loader,loss,device):  # 验证阶段不需要 “更新模型参数”，而 optimizer 仅用于参数更新
    model.eval()    # 设置模型为评估模式
    total_loss = 0  # 记录累计测试损失

    with torch.no_grad():   # 在测试阶段，禁用梯度计算，节省内存和计算资源
        for input,target in test_loader:     # 遍历测试数据加载器
            input, target = input.to(device), target.to(device)   # 将输入和目标数据移动到指定设备（CPU或GPU）
            # 前向传播(推理预测)
            output = model(input)
            # 计算损失
            loss_value = loss(input,target)
            # 累计损失
            """
            # loss_value：深度学习中计算出的损失值，本质是 PyTorch 标量张量（比如 tensor(0.8923)），而非普通 Python 浮点数；
            # loss_value.item()：从这个标量张量中提取出对应的 Python 原生数值（比如 0.8923），而非保留张量类型。
            """
            total_loss += loss_value.item()  # 将当前批次的损失值（标量）添加到累计损失中
    # 计算测试(验证)平均损失
    test_loss = total_loss / len(test_loader)   # “所有批次的损失总和” 除以 “批次数量”
    return test_loss

# return使用的判断标准：你是否需要在函数外部使用函数内部计算的结果。