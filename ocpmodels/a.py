import os
import torch
import numpy as np
from ocpmodels.common.registry import registry
from ocpmodels.datasets import LmdbDataset
from torch.utils.data import DataLoader
import logging

# 设置路径
DATA_PATH = r"F:\SurFF\SurFF_coreDataFliles\ocp\data\example"
MODEL_PATH = r"F:\SurFF\SurFF_coreDataFliles\ocp\checkpoints\2024-03-03-23-57-52\best_checkpoint.pt"
OUTPUT_PATH = r"F:\SurFF\predictions"

# 创建输出目录
os.makedirs(OUTPUT_PATH, exist_ok=True)

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model(checkpoint_path):
    """加载预训练模型"""
    logger.info(f"加载模型从: {checkpoint_path}")

    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 获取模型配置
    config = checkpoint['config']

    # 创建模型实例
    model = registry.get_model_class(config['model'])(**config['model_attributes'])

    # 加载权重
    model.load_state_dict(checkpoint['state_dict'])

    # 设置为评估模式
    model.eval()

    logger.info(f"模型加载成功！参数数量: {model.num_params:,}")
    return model, config


def prepare_dataloader(data_path, batch_size=32):
    """准备数据加载器"""
    logger.info(f"加载数据集从: {data_path}")

    # 创建数据集
    dataset = LmdbDataset({
        'src': data_path,
        'normalize_labels': False,  # 预测时不需要归一化
    })

    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Windows上建议设为0
        collate_fn=dataset.collate_fn
    )

    logger.info(f"数据集大小: {len(dataset)} 个结构")
    return dataloader, dataset


def run_predictions(model, dataloader, device='cpu'):
    """运行批量预测"""
    logger.info(f"开始在 {device} 上运行预测...")

    model = model.to(device)
    all_predictions = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            logger.info(f"处理批次 {batch_idx + 1}/{len(dataloader)}")

            # 将数据移到设备上
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)

            # 运行预测
            if model.regress_forces:
                energy, forces = model(batch)
                predictions = {
                    'energy': energy.cpu().numpy(),
                    'forces': forces.cpu().numpy()
                }
            else:
                energy = model(batch)
                predictions = {
                    'energy': energy.cpu().numpy()
                }

            # 添加元数据
            predictions['batch_idx'] = batch_idx
            predictions['natoms'] = batch['natoms'].cpu().numpy()
            predictions['atomic_numbers'] = batch['atomic_numbers'].cpu().numpy()

            all_predictions.append(predictions)

    logger.info("预测完成！")
    return all_predictions


def save_predictions(predictions, output_path):
    """保存预测结果"""
    import pandas as pd

    # 整理结果
    results = []
    for batch_pred in predictions:
        energies = batch_pred['energy'].flatten()

        for i, energy in enumerate(energies):
            results.append({
                'batch_idx': batch_pred['batch_idx'],
                'sample_idx': i,
                'energy_eV': energy,
                'num_atoms': batch_pred['natoms'][i],
            })

    # 创建DataFrame
    df = pd.DataFrame(results)

    # 保存为CSV
    csv_path = os.path.join(output_path, 'predictions.csv')
    df.to_csv(csv_path, index=False)

    # 保存为numpy格式
    np_path = os.path.join(output_path, 'predictions.npy')
    np.save(np_path, predictions)

    logger.info(f"预测结果已保存到: {csv_path}")
    logger.info(f"统计信息:\n{df.describe()}")

    return df


def main():
    """主函数"""
    logger.info("开始SurFF预测流程")

    # 选择设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"使用设备: {device}")

    try:
        # 1. 加载模型
        model, config = load_model(MODEL_PATH)

        # 2. 准备数据
        dataloader, dataset = prepare_dataloader(DATA_PATH, batch_size=8)

        # 3. 运行预测
        predictions = run_predictions(model, dataloader, device)

        # 4. 保存结果
        df = save_predictions(predictions, OUTPUT_PATH)

        logger.info("全部完成！")

    except Exception as e:
        logger.error(f"运行过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()