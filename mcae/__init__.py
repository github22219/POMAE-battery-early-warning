"""mcae —— Physical Multi-Channel AutoEncoder 电池热失控早期诊断包。

模块结构：
- config:         matplotlib 全局样式、特征类型推断
- data_utils:     数据结构 (FileData, NormStats)、文件加载与预处理
- dataset:        序列数据集 (SeqDataset)
- models:         模型定义 (PhysicalMCAE) 及权重加载
- training:       物理增强训练循环、损失函数、KL 退火
- evaluation:     评分、阈值判定、结果导出
- visualization:  所有绘图函数 (训练曲线、t-SNE、拟合精度等)
- ecm_physics:    电池物理模型 (ECM, OCV-SOC, 自适应权重)
"""

from .config import (
    infer_feature_kind, t_label, get_display_name, get_display_unit,
)

from .data_utils import (
    FileData, NormStats,
    find_normal_files, find_fault_files,
    split_files_temporal, split_files_by_file, split_files_custom_5deg_aging,
    split_files_custom_5deg_stratified, split_files_mixed_temp,
    split_fault_files,
    load_file, _align_response_to_zero, compute_stats, apply_stats,
    _read_fault_onset_map,
)

from .dataset import SeqDataset

from .models import (
    PhysicalMCAE, load_pretrained_weights,
)

from .training import (
    train_model, physics_loss_fn,
)

from .evaluation import (
    score_file, aggregate_score, save_results,
    _consecutive_exceedance_mask, extract_true_pred_for_model,
)

from .visualization import (
    plot_scores, plot_training, plot_loss_convergence, plot_kld_convergence,
    plot_confusion, plot_roc, plot_feature_contrib, plot_score_distribution,
    generate_fitting_accuracy_plots,
    generate_reconstruction_curve_plots,
    plot_physics_loss_convergence, plot_physics_loss_train_val,
    plot_adaptive_weights, plot_ecm_params_convergence,
    plot_ecm_fitted_params, plot_ecm_params_normal_vs_fault,
    generate_ecm_fit_plots,
    compute_tsne_features_for_all, plot_tsne_target_profile,
)

from .ecm_physics import (
    BatteryECM, AdaptiveLossWeights,
    ocv_from_soc, docv_dsoc,
)

# augmentation 模块已移除（仅正常数据训练，DT无法生成故障样本）
