import os
import random
import re
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm


def extract_formula_from_name(folder_name):
    """
    从文件夹名称中提取化学式部分
    例如: Au1Mo3U12_0192 -> Au1Mo3U12
    """
    if '_' in folder_name:
        formula = folder_name.split('_')[0]
        # 检查是否是有效的化学式格式
        if re.match(r'^[A-Z][a-z]?\d*([A-Z][a-z]?\d*)*$', formula):
            return formula

    # 匹配连续的字母数字组合（以字母开头）
    match = re.match(r'^([A-Za-z]+\d+[A-Za-z\d]*)', folder_name)
    if match:
        return match.group(1)

    return folder_name


def analyze_categories(data_path):
    """
    分析数据集的类别分布（按化学式）
    """
    data_path = Path(data_path)
    all_folders = [f for f in data_path.iterdir() if f.is_dir()]

    categories = defaultdict(list)
    for folder in all_folders:
        formula = extract_formula_from_name(folder.name)
        categories[formula].append(folder)

    print("\n📊 数据集类别分布（按化学式）:")
    print("=" * 60)
    for formula, folders in sorted(categories.items(), key=lambda x: len(x[1]), reverse=True)[:20]:
        print(f"   {formula}: {len(folders)} 个样本 ({len(folders) / len(all_folders) * 100:.1f}%)")
    if len(categories) > 20:
        print(f"   ... 共{len(categories)}种化学式")
    print("=" * 60)

    return categories


def stratified_split_by_formula(data_path, train_size, val_size, test1_size, test2_size, random_seed=42):
    """
    基于化学式的分层抽样
    """
    random.seed(random_seed)
    data_path = Path(data_path)
    all_folders = [f for f in data_path.iterdir() if f.is_dir()]

    # 按化学式分组
    categories = defaultdict(list)
    for folder in all_folders:
        formula = extract_formula_from_name(folder.name)
        categories[formula].append(folder)

    total_samples = len(all_folders)
    target_total = train_size + val_size + test1_size + test2_size

    print(f"\n📊 总样本数: {total_samples}")
    print(f"🎯 目标总数: {target_total}")
    print(f"📌 化学式种类: {len(categories)}")

    if total_samples < target_total:
        print(f"\n⚠️ 警告: 可用样本不足，将调整目标数量")
        scale = total_samples / target_total
        train_size = int(train_size * scale)
        val_size = int(val_size * scale)
        test1_size = int(test1_size * scale)
        test2_size = total_samples - train_size - val_size - test1_size
        print(f"📌 调整后: 训练={train_size}, 验证={val_size}, 测试1={test1_size}, 测试2={test2_size}")

    # 计算每个类别的比例
    train_ratio = train_size / total_samples
    val_ratio = val_size / total_samples
    test1_ratio = test1_size / total_samples
    test2_ratio = test2_size / total_samples

    print(f"\n🎯 划分比例:")
    print(f"   训练集: {train_ratio:.1%} ({train_size})")
    print(f"   验证集: {val_ratio:.1%} ({val_size})")
    print(f"   测试集1: {test1_ratio:.1%} ({test1_size})")
    print(f"   测试集2: {test2_ratio:.1%} ({test2_size})")

    train_set = []
    val_set = []
    test1_set = []
    test2_set = []

    print("\n📊 分层抽样中（按化学式）...")

    for formula, folders in tqdm(categories.items(), desc="处理化学式"):
        category_size = len(folders)

        # 计算该化学式应分配的样本数
        n_train = int(category_size * train_ratio)
        n_val = int(category_size * val_ratio)
        n_test1 = int(category_size * test1_ratio)
        n_test2 = category_size - n_train - n_val - n_test1

        # 确保每个类别至少有一个样本（如果类别足够大）
        if category_size >= 4:
            n_train = max(1, n_train)
            n_val = max(1, n_val) if val_size > 0 else 0
            n_test1 = max(1, n_test1) if test1_size > 0 else 0
            n_test2 = max(0, n_test2)
        elif category_size == 3:
            n_train, n_val, n_test1, n_test2 = 1, 1, 1, 0
        elif category_size == 2:
            n_train, n_val, n_test1, n_test2 = 1, 1, 0, 0
        elif category_size == 1:
            n_train, n_val, n_test1, n_test2 = 1, 0, 0, 0

        # 确保不超过类别大小
        if n_train + n_val + n_test1 + n_test2 > category_size:
            diff = (n_train + n_val + n_test1 + n_test2) - category_size
            if n_test2 >= diff:
                n_test2 -= diff
            elif n_test1 >= diff:
                n_test1 -= diff
            elif n_val >= diff:
                n_val -= diff
            else:
                n_train -= diff

        # 随机打乱
        random.shuffle(folders)

        # 分配样本
        idx = 0
        if n_train > 0:
            train_set.extend(folders[idx:idx + n_train])
            idx += n_train
        if n_val > 0:
            val_set.extend(folders[idx:idx + n_val])
            idx += n_val
        if n_test1 > 0:
            test1_set.extend(folders[idx:idx + n_test1])
            idx += n_test1
        if n_test2 > 0 and idx < category_size:
            test2_set.extend(folders[idx:idx + n_test2])

    print(f"\n📊 初步分配结果:")
    print(f"   训练集: {len(train_set)}/{train_size}")
    print(f"   验证集: {len(val_set)}/{val_size}")
    print(f"   测试集1: {len(test1_set)}/{test1_size}")
    print(f"   测试集2: {len(test2_set)}/{test2_size}")

    # 精确调整到目标数量
    print("\n🔧 精确调整数据集大小...")
    train_set = adjust_set_size(train_set, train_size, [val_set, test1_set, test2_set])
    val_set = adjust_set_size(val_set, val_size, [train_set, test1_set, test2_set])
    test1_set = adjust_set_size(test1_set, test1_size, [train_set, val_set, test2_set])
    test2_set = adjust_set_size(test2_set, test2_size, [train_set, val_set, test1_set])

    return train_set, val_set, test1_set, test2_set


def adjust_set_size(data_set, target_size, other_sets):
    """
    调整数据集大小到目标数量
    """
    data_set = list(data_set)

    if len(data_set) == target_size:
        return data_set

    if len(data_set) > target_size:
        # 如果太多，随机删除
        return random.sample(data_set, target_size)
    else:
        # 如果太少，从其他集合补充
        shortage = target_size - len(data_set)
        all_others = []
        for other_set in other_sets:
            all_others.extend(list(other_set))

        if len(all_others) >= shortage:
            supplement = random.sample(all_others, shortage)
            data_set.extend(supplement)
            # 从原集合中移除
            for sample in supplement:
                for other_set in other_sets:
                    if sample in other_set:
                        other_set.remove(sample)
                        break
        else:
            print(f"   ⚠️ 无法达到目标 {target_size}，当前: {len(data_set)}")

        return data_set


def copy_folders_to_target(folder_list, target_dir, source_root, copy_mode='symlink'):
    """
    将文件夹复制/链接到目标目录
    """
    target_path = Path(target_dir)
    source_root = Path(source_root)

    target_path.mkdir(parents=True, exist_ok=True)

    success_count = 0
    for folder in tqdm(folder_list, desc=f"处理 {target_path.name}"):
        source = Path(folder) if isinstance(folder, Path) else Path(folder)
        dest = target_path / source.name

        if dest.exists():
            continue

        try:
            if copy_mode == 'symlink':
                # 创建符号链接
                os.symlink(str(source.absolute()), str(dest))
            elif copy_mode == 'hardlink':
                # 硬链接
                os.link(str(source.absolute()), str(dest))
            else:
                # 实际复制
                shutil.copytree(source, dest)
            success_count += 1
        except Exception as e:
            print(f"   ❌ 失败 {source.name}: {e}")

    print(f"   ✅ 成功处理 {success_count}/{len(folder_list)} 个文件夹")


def save_split_info(train_set, val_set, test1_set, test2_set, output_dir):
    """
    保存划分信息到文本文件
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存每个集合的文件夹列表
    splits = {
        'train.txt': train_set,
        'val.txt': val_set,
        'test1.txt': test1_set,
        'test2.txt': test2_set
    }

    for filename, folders in splits.items():
        with open(output_dir / filename, 'w', encoding='utf-8') as f:
            for folder in folders:
                f.write(f"{folder.name}\n")

    # 保存详细统计报告
    with open(output_dir / 'split_statistics.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("数据集划分统计报告（按化学式分层）\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"训练集: {len(train_set)} 个文件夹\n")
        f.write(f"验证集: {len(val_set)} 个文件夹\n")
        f.write(f"测试集1: {len(test1_set)} 个文件夹\n")
        f.write(f"测试集2: {len(test2_set)} 个文件夹\n")
        f.write(f"总计: {len(train_set) + len(val_set) + len(test1_set) + len(test2_set)}\n\n")

        expected_total = 1100 + 120 + 120 + 64
        actual_total = len(train_set) + len(val_set) + len(test1_set) + len(test2_set)
        f.write(f"预期总数: 1100+120+120+64 = {expected_total}\n")
        f.write(f"实际总数: {actual_total}\n")

        if actual_total == expected_total:
            f.write("✅ 数量匹配!\n\n")
        else:
            f.write(f"⚠️ 数量不匹配，相差 {actual_total - expected_total}\n\n")

        # 统计每个集合的化学式分布
        f.write("=" * 70 + "\n")
        f.write("各集合化学式分布:\n")
        f.write("=" * 70 + "\n")

        for name, folders in splits.items():
            f.write(f"\n{name} (共{len(folders)}个):\n")
            formulas = defaultdict(int)
            for folder in folders:
                formula = extract_formula_from_name(folder.name)
                formulas[formula] += 1

            for formula, count in sorted(formulas.items(), key=lambda x: x[1], reverse=True)[:20]:
                f.write(f"   {formula}: {count} ({count / len(folders) * 100:.1f}%)\n")
            if len(formulas) > 20:
                f.write(f"   ... 共{len(formulas)}种化学式\n")


def main():
    # 配置参数
    DATA_ROOT = r"H:\zfm\zfm3\dataset\all"
    OUTPUT_ROOT = r"H:\zfm\zfm3\dataset\split_datasets"

    # 划分数量
    TRAIN_SIZE = 1100
    VAL_SIZE = 120
    TEST1_SIZE = 120
    TEST2_SIZE = 64

    # 复制模式: 'symlink'(符号链接,推荐), 'copy'(实际复制), 'hardlink'(硬链接)
    COPY_MODE = 'symlink'

    print("=" * 70)
    print("数据集分层划分工具（按化学式）")
    print("=" * 70)
    print(f"数据源: {DATA_ROOT}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print(f"目标划分: 训练={TRAIN_SIZE}, 验证={VAL_SIZE}, 测试1={TEST1_SIZE}, 测试2={TEST2_SIZE}")
    print(f"复制模式: {COPY_MODE}")
    print("=" * 70)

    # 检查源路径
    data_path = Path(DATA_ROOT)
    if not data_path.exists():
        print(f"❌ 错误: 路径不存在 - {DATA_ROOT}")
        return

    # 显示前20个文件夹名称示例
    print("\n📝 文件夹名称示例（前20个）:")
    all_folders = sorted([f for f in data_path.iterdir() if f.is_dir()])
    for i, folder in enumerate(all_folders[:20]):
        formula = extract_formula_from_name(folder.name)
        print(f"   {i + 1}. {folder.name} -> 化学式: {formula}")

    # 分析类别分布
    print("\n🔍 分析数据集化学式分布...")
    categories = analyze_categories(DATA_ROOT)

    # 询问是否继续
    response = input("\n是否继续划分数据集? (y/n): ")
    if response.lower() != 'y':
        return

    # 执行分层抽样
    train_set, val_set, test1_set, test2_set = stratified_split_by_formula(
        DATA_ROOT, TRAIN_SIZE, VAL_SIZE, TEST1_SIZE, TEST2_SIZE
    )

    # 输出划分结果
    print(f"\n✅ 划分完成:")
    print(f"   训练集: {len(train_set)}/{TRAIN_SIZE}")
    print(f"   验证集: {len(val_set)}/{VAL_SIZE}")
    print(f"   测试集1: {len(test1_set)}/{TEST1_SIZE}")
    print(f"   测试集2: {len(test2_set)}/{TEST2_SIZE}")

    # 保存划分信息
    print("\n💾 保存划分信息...")
    save_split_info(train_set, val_set, test1_set, test2_set, OUTPUT_ROOT)

    # 询问是否创建文件结构
    response = input("\n是否创建文件夹结构并复制/链接文件? (y/n): ")
    if response.lower() == 'y':
        print("\n📁 创建数据集文件夹结构...")

        # 创建各个集合的文件夹
        copy_folders_to_target(train_set, OUTPUT_ROOT + '/train', DATA_ROOT, COPY_MODE)
        copy_folders_to_target(val_set, OUTPUT_ROOT + '/val', DATA_ROOT, COPY_MODE)
        copy_folders_to_target(test1_set, OUTPUT_ROOT + '/test1', DATA_ROOT, COPY_MODE)
        copy_folders_to_target(test2_set, OUTPUT_ROOT + '/test2', DATA_ROOT, COPY_MODE)

        print("\n✅ 文件夹结构创建完成!")
        print(f"   - {OUTPUT_ROOT}/train/")
        print(f"   - {OUTPUT_ROOT}/val/")
        print(f"   - {OUTPUT_ROOT}/test1/")
        print(f"   - {OUTPUT_ROOT}/test2/")

    print(f"\n✨ 全部完成！")
    print(f"📄 划分信息已保存到: {OUTPUT_ROOT}")
    print(f"   - train.txt, val.txt, test1.txt, test2.txt")
    print(f"   - split_statistics.txt")


if __name__ == "__main__":
    main()