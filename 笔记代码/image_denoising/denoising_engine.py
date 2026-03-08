# 训练和向前传递的实现
__all__ = ['train_epoch', 'test_epoch']

import torch
# 定义一个轮次epoch训练的函数
def train_epoch(model, train_loader, loss, optimizer, device):
    model.train()   # 开启训练模式

    total_loss = 0 # 记录累计训练损失

    for input, target in train_loader:
        input, target = input.to(device), target.to(device)  # 将数据加载到设备上
        # 1. 前向传播，得到预测输出
        output = model(input)
        # 2. 计算损失
        loss_value = loss(output, target)
        # 3. 反向传播，计算梯度
        loss_value.backward()
        # 4. 更新参数
        optimizer.step()
        # 5. 梯度清零
        optimizer.zero_grad()

        # 累加当前轮次损失
        total_loss +=loss_value.item()          # item() 是 PyTorch 张量的内置方法，仅对 “标量张量” 有效

    # 返回本轮次训练平均损失
    return total_loss / len(train_loader)

# 定义一次测试(验证)的函数,返回评价指标(损失值)
def test_epoch(model, test_loader, loss, device):
    model.eval()   # 开启验证模式
    total_loss = 0 # 记录累计验证损失

    with torch.no_grad():   # 关闭梯度计算
        for input, target in test_loader:
            input, target = input.to(device), target.to(device)  # 将数据加载到设备上
            # 前向传播(推理预测)
            output = model(input)
            # 计算损失
            loss_value = loss(output, target)
            # 累加当前轮次损失
            total_loss += loss_value.item()

    # 计算测试(验证)平均损失
    test_loss = total_loss / len(test_loader)
    return test_loss
