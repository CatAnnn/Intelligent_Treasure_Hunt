__all__ = ['train_epoch', 'test_epoch', 'create_embeddings', 'compute_similar_images']

import torch

# 定义一个轮次epoch训练的函数
def train_epoch(encoder,decoder,train_loader,loss,optimizer,device):
    encoder.train()   # 设置编码器为训练模式
    decoder.train()   # 设置解码器为训练模式
    total_loss = 0    # 累积训练损失值

    for input,target in train_loader:
        input,target = input.to(device),target.to(device)
        # 1. 前向传播
        encoder_feature = encoder(input)  # 获取输入图像的嵌入向量
        output = decoder(encoder_feature)  # 使用解码器生成输出图像
        # 2. 计算损失
        loss_value = loss(output,target)
        # 3. 反向传播
        loss_value.backward()  # 反向传播计算梯度
        # 4. 更新参数
        optimizer.step()       # 更新模型参数
        # 5. 梯度清零
        optimizer.zero_grad()  # 清零梯度，准备下一次迭代

        # 累加当前轮次损失
        total_loss += loss_value.item()
    # 返回本轮次训练平均损失
    return total_loss / len(train_loader)  # 计算并返回平均损失值

# 定义一次测试(验证)的函数，返回评价指标(损失值)
def test_epoch(encoder,decoder,test_loader,loss,device):
    encoder.eval()    # 设置编码器为评估模式
    decoder.eval()    # 设置解码器为评估模式
    total_loss = 0    # 累积测试损失值

    with torch.no_grad():  # 在测试过程中不计算梯度
        for input,target in test_loader:
            input,target = input.to(device),target.to(device)
            # 前向传播(推理预测)
            encoder_feature = encoder(input)  # 获取输入图像的嵌入向量
            output = decoder(encoder_feature)  # 使用解码器生成输出图像
            # 计算损失
            loss_value = loss(output,target)
            # 累积损失
            total_loss += loss_value.item()
    # 计算测试(验证)平均损失
    test_loss = total_loss / len(test_loader)
    return test_loss

# 对全量数据集生成图片嵌入式表达(编码器推理)，返回ndarray
def create_embeddings(encoder,full_loader,device):
    encoder.eval()  # 设置编码器为评估模式
    embeddings = torch.empty(0)

    with torch.no_grad():  # 在推理过程中不计算梯度
        for input,target in full_loader:  # 遍历全量数据集，获取输入图像
            input = input.to(device)        # 只需要使用输入图像数据
            # 编码器前向推理
            output = encoder(input).cpu()  # 获取输入图像的嵌入向量，并将其移回CPU
            # 将当前批次图像的特征（N=32, 256, 2, 2）拼接到嵌入张量中
            embeddings = torch.cat((embeddings, output), dim=0)

        # 将嵌入张量（N, 256, 2, 2）转换为二维嵌入矩阵（N, 1024）
        embeddings = embeddings.reshape(embeddings.shape[0], -1).numpy()
        return embeddings

from sklearn.neighbors import NearestNeighbors
# 计算相似图片：输入一张图片的张量数据，返回数据库中最相似的K个图片索引列表
def compute_similar_images(encoder,image_tensor,num_images,embeddings,device):
    # 1. 将图像移动至设备
    image_tensor = image_tensor.to(device)
    # 2. 前向传播，得到输入图像的嵌入表达(形状 (256, 2, 2) 特征)，转为 ndarray
    with torch.no_grad():
        image_embedding = encoder(image_tensor).cpu().numpy()       # 转换为CPU适配后续操作：NumPy、文件保存等仅支持 CPU 张量，提前转 CPU 避免后续重复切换设备；
    # 3. 转为二维结构，(N,m),m为向量维度
    image_vector = image_embedding.reshape(( image_embedding.shape[0], -1 ))
    # 4. 定义一个KNN模型
    knn = NearestNeighbors(n_neighbors=num_images, metric='cosine')  # n_neighbors:返回最相似的K个邻居，metric(指标):使用余弦相似度计算距离
    # 5. 训练模型(在嵌入矩阵上拟合)
    knn.fit(embeddings)  # embeddings:全量数据集的嵌入矩阵，形状为 (N, m)
    # 6. 查询k近邻
    _,indices = knn.kneighbors(image_vector)  # 返回距离和索引，_表示距离，indices是最相似的K个图片的索引列表
    return indices.tolist()  # 将索引列表转换为 Python 列表并返回