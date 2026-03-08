#  项目配置信息
# 数据目录路径及预处理配置
IMG_PATH = "../common/dataset/"
IMG_H = 68  # 输入图像高度
IMG_W = 68  # 输入图像宽度

# 随机性相关配置
SEED = 42  # 随机种子，确保结果可复现
TRAIN_RATIO = 0.75  # 训练集占总数据的比例，剩余部分作为测试集
VAL_RATIO = 1 - TRAIN_RATIO  # 验证集占总数据的比例
NOISE_RATIO = 0.5  # 噪声因子，添加噪声的比例，控制噪声强度

# 训练超参数
LEARNING_RATE = 1e-3  # 学习率，控制模型参数更新的步长
TRAIN_BATCH_SIZE = 32  # 训练批量大小，每次训练使用的样本数量
VAL_BATCH_SIZE = 32    # 验证批量大小，每次验证使用的样本数量
TEST_BATCH_SIZE = 32    # 测试批量大小，每次测试使用的样本数量，通常与验证批量大小相同
EPOCHS = 30  # 训练轮数，整个训练数据将被迭代的次数

# 模型接口相关配置
PACKAGE_NAME = "image_denoising"  # 项目包名，方便在代码中引用模块
DENOISER_MODEL_NAME = "denoiser.pt"  # 模型文件名，保存训练好的模型参数
