# similarity:相似性
# 数据目录路径及预处理配置
IMG_PATH = "../common/dataset/"
IMG_H = 64  # 输入图像高度
IMG_W = 64  # 输入图像宽度

# 随机性相关配置
SEED = 42  # 随机种子，确保结果可复现
TRAIN_RATIO = 0.75  # 训练集占总数据的比例，剩余部分作为测试集
TEST_RATIO = 1 - TRAIN_RATIO

# 训练超参数
LEARNING_RATE = 1e-3  # 学习率，控制模型参数更新的步长
TRAIN_BATCH_SIZE = 32  # 训练批量大小，每次训练使用的样本数量
VAL_BATCH_SIZE = 32
TEST_BATCH_SIZE = 32    # 测试批量大小，每次测试使用的样本数量，通常与验证批量大小相同
FULL_BATCH_SIZE = 32   # 全量批量大小(为生成图片嵌入，写入向量数据库)
EPOCHS = 30  # 训练轮数，整个训练数据将被迭代的次数

# 模型接口相关配置
PACKAGE_NAME = "image_similarity"  # 项目包名，方便在代码中引用模块
ENCODER_MODEL_NAME = "encoder.pt"  # 编码器模型参数保存文件
DECODER_MODEL_NAME = "decoder.pt"  # 解码器模型参数保存文件
EMBEDDING_NAME = "embedding.npy"  # 特征向量嵌入文件（向量数据库）
# .npy 是 NumPy 专属的二进制文件格式，专门用于存储 NumPy 数组（ndarray）
# —— 而嵌入向量（embeddings）的核心存储形式就是 NumPy 数组（比如形状为 [样本数, 嵌入维度] 的矩阵），因此用 .npy 是最适配、最高效的选择。