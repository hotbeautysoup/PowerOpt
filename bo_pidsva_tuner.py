"""
贝叶斯优化PIDSVA整定器

基于高斯过程的贝叶斯优化算法，自动搜索最优的电机控制参数(kS, kV, kA, kP, kD, kI)。

流程:
    1. 生成5组初始参数（SysID/激进/保守/随机）构建初始代理模型
    2. BO迭代:
       - 通过EI采集函数获取下一组测试参数
       - 运行测试（小阶跃/斜坡/大阶跃）并评分
       - 更新高斯过程代理模型
    3. 返回最优参数

调底盘示例

def test_fn(params):
    robot.set_pid(params)  # params = [kS, kV, kA, kP, kD, kI]
    
    # 运行三组测试，每组返回 (actual_velocity, target_velocity)
    # 数据采样率固定
    return {
        'small': robot.run_small_step(),  # 0-1m/s 阶跃
        'ramp':  robot.run_ramp(),        # 0-3m/s 斜坡
        'large': robot.run_large_step(),  # 0-3m/s 阶跃
    }

# 采样率100Hz (dt=0.01)
best_params = optimize(test_fn, dt=0.01, kP=(0, 2), max_iter=50)
print(f"最优参数: {best_params}")  # [kS, kV, kA, kP, kD, kI]
"""

import numpy as np
from scipy import signal
from typing import Callable, Dict, Tuple, List
from skopt import Optimizer
from skopt.space import Real
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C


# =============================================================================
# 评分配置
# =============================================================================

class Weights:
    """
    评分权重配置类
    
    总分 = max_score - (W1*超调² + W2*振荡 + W3*响应时间 + W4*平滑性)
    如果对超调敏感，提高 overshoot
    如果要求快速响应，提高 response_time
    """
    overshoot = 100.0       # 超调惩罚系数
    oscillation = 80.0      # 振荡惩罚系数
    response_time = 50.0    # 响应时间惩罚系数
    smoothness = 30.0       # 平滑性惩罚系数(jerk方差)
    max_score = 1000.0      # 满分基准

    w_small = 0.3           # 小阶跃测试权重
    w_ramp = 0.3            # 斜坡测试权重
    w_large = 0.4           # 大阶跃测试权重


# =============================================================================
# 数据预处理
# =============================================================================

def _preprocess(v: np.ndarray, dt: float) -> np.ndarray:
    """
    速度曲线预处理
    
    处理流程:
        去跳值: 3-sigma准则剔除异常点
        低通滤波: Butterworth滤波器去噪
    
    参数:
        v: 原始速度数组
        dt: 采样间隔
    
    返回:
        v_filtered: 处理后的速度数组
    """
    v = np.asarray(v, dtype=float).copy()
    
    # 去跳值
    diff = np.diff(v)
    thr = np.mean(np.abs(diff)) + 3 * np.std(np.abs(diff))
    for i in np.where(np.abs(diff) > thr)[0]:
        if 0 < i < len(v) - 1:
            v[i+1] = (v[i] + v[i+2]) / 2
    
    # 低通滤波（10Hz截止）
    fs = 1.0 / dt
    b, a = signal.butter(2, 10 / (0.5 * fs), btype='low')
    return signal.filtfilt(b, a, v)


# =============================================================================
# 评分函数
# =============================================================================

def _score(actual: np.ndarray, target: np.ndarray, dt: float) -> float:
    """
    单组速度曲线评分
    
    超调量(overshoot): 最大超出目标速度的百分比*16
    振荡(oscillation): 达到目标速度后的波动面积
    响应时间(response_time): 达到95%目标速度的时间
    平滑性(smoothness): 加速度变化率(jerk)的标准差
    
    稳态误差处理:
        若稳态误差>10%，以实际速度稳态均值作为目标值重新计算
    
    参数:
        actual: 实际速度
        target: 目标速度
        dt: 采样间隔（秒）
    
    返回:
        得分（越高越好，满分1000）
    """
    # 预处理数据
    actual = _preprocess(actual, dt)
    target = _preprocess(target, dt)
    
    # 生成时间轴
    t = np.arange(len(actual)) * dt
    
    # 确定有效目标速度（处理稳态误差大的情况）
    steady_a = np.mean(actual[int(len(actual)*0.7):])
    steady_t = np.mean(target[int(len(target)*0.7):])
    v_target = steady_a if abs(steady_a - steady_t) / (abs(steady_t) + 1e-6) > 0.1 else steady_t
    
    # 超调量 - 最大超出百分比*16（非线性，惩罚系数为100时，10%超调扣256分，20%超调扣1024分）
    overshoot = 16 * (max(0, np.max(actual) - v_target) / (v_target + 1e-6))
    
    # 响应时间（达到95%目标速度）
    idx_95 = np.where(actual >= v_target * 0.95)[0]
    if len(idx_95) > 0:
        t95 = t[idx_95[0]] - t[0]
    else:
        t95 = t[-1] - t[0]  # 未达到，给予最大时间惩罚
    
    # 振荡面积（达到目标速度后，以目标速度为基准计算偏差面积）
    idx_100 = np.where(actual >= v_target)[0]
    if len(idx_100) > 0:
        idx = idx_100[0]
        osc = np.trapezoid(np.abs(actual[idx:] - v_target), dx=dt) / (v_target * (t[-1] - t[idx]) + 1e-6)
    else:
        osc = 1.0  # 未达到目标，给予最大振荡惩罚
    
    # 平滑性 - jerk（加速度变化率）的标准差
    jerk = np.gradient(np.gradient(actual, dt), dt)
    smooth = np.sqrt(np.var(jerk)) / 100.0
    
    # 计算总分
    w = Weights
    penalty = w.overshoot * overshoot**2 + w.oscillation * osc + w.response_time * t95 + w.smoothness * smooth
    return max(0.0, w.max_score - penalty)


def _eval_all(data: Dict[str, Tuple], dt: float) -> float:
    """
    三组测试加权总评分
    
    参数:
        data: 包含三组测试数据的字典，格式为 {'small': (actual, target), 'ramp': ..., 'large': ...}
        dt: 采样间隔（秒）
    
    返回:
        加权总分
    """
    w = Weights
    s1 = _score(*data['small'], dt)
    s2 = _score(*data['ramp'], dt)
    s3 = _score(*data['large'], dt)
    return s1 * w.w_small + s2 * w.w_ramp + s3 * w.w_large


# =============================================================================
# 初始参数生成
# =============================================================================

def _generate_initial_params(low: np.ndarray, high: np.ndarray) -> List[np.ndarray]:
    """
    生成5组初始参数用于启动BO
    
    初始点策略:
        1. SysID参数: 实际SysID结果
        2. 激进参数: 高kP/kD，追求快速响应
        3. 保守参数: 低kP/kD，追求稳定性
        4-5. 随机参数: 在参数空间内均匀随机
    
    参数:
        low: 各参数下界
        high: 各参数上界
    
    返回:
        5组初始参数列表
    """
    params_list = [
        np.array([0.1, 1.5, 0.3, 0.5, 0.1, 0.0]),   # SysID结果
        np.array([0.2, 2.5, 0.5, 0.9, 0.4, 0.0]),   # 激进参数（高增益）
        np.array([0.05, 1.0, 0.1, 0.1, 0.05, 0.0]), # 保守参数（低增益）
    ]
    
    for _ in range(5 - len(params_list)):
        rand_params = np.random.uniform(low, high)
        params_list.append(rand_params)
    
    return params_list


# =============================================================================
# 贝叶斯优化主接口
# =============================================================================

def optimize(
    test_fn: Callable[[np.ndarray], Dict[str, Tuple]],
    dt: float,
    kS: tuple = (0.0, 0.5),
    kV: tuple = (0.0, 5.0),
    kA: tuple = (0.0, 2.0),
    kP: tuple = (0.0, 1.0),
    kD: tuple = (0.0, 0.5),
    kI: tuple = (0.0, 0.0),
    max_iter: int = 50,
    early_stop: int = 5,
) -> np.ndarray:
    """
    BO主函数
    
    优化流程:
        1. 运行5组初始参数测试，构建初始代理模型
        2. 迭代运行BO:
           - EI采集函数选择下一测试点
           - 运行测试并评分
           - 更新高斯过程模型
        3. 早停或达到max_iter后返回最优参数
    
    BO配置:
        - 代理模型: 高斯过程（Matern 5/2核 + 常数均值）
        - 采集函数: EI（Expected Improvement, xi=0.01）
        - 噪声水平: alpha=0.1
    
    参数:
        test_fn: 测试函数，接收参数数组[kS,kV,kA,kP,kD,kI]，返回三组测试数据
                返回格式: {'small': (actual, target), 'ramp': ..., 'large': ...}
        kS: 静摩擦补偿参数范围 (min, max)
        kV: 速度反馈增益范围 (min, max)
        kA: 加速度反馈增益范围 (min, max)
        kP: 比例增益范围 (min, max)
        kD: 微分增益范围 (min, max)
        kI: 积分增益范围 (min, max)，默认为零
        dt: 采样时间间隔（秒），默认0.01s（100Hz）
        max_iter: BO迭代次数（不含初始5组），默认50
        early_stop: 连续多少轮改进<1%则停止，默认5轮
    
    返回:
        最优参数数组 [kS, kV, kA, kP, kD, kI]
    """
    # 参数边界
    low = np.array([kS[0], kV[0], kA[0], kP[0], kD[0], kI[0]])
    high = np.array([kS[1], kV[1], kA[1], kP[1], kD[1], kI[1]])
    
    # 生成初始参数
    initial_params = _generate_initial_params(low, high)
    
    # 创建BO优化器
    # 核函数: Matern 5/2+ 常数均值
    # 采集函数: EI
    opt = Optimizer(
        dimensions=[Real(l, h) for l, h in zip(low, high)],
        base_estimator=GaussianProcessRegressor(
            kernel=C(1.0) * Matern(length_scale=1.0, nu=2.5),
            alpha=0.1,  # 噪声水平
            normalize_y=True,
        ),
        n_initial_points=len(initial_params),
        acq_func="EI",
        acq_func_kwargs={"xi": 0.01},  # 探索参数
    )
    
    # 优化状态
    best_score = -np.inf
    best_params = None
    no_improve = 0
    
    # 主循环：初始测试 + BO迭代
    total_iters = len(initial_params) + max_iter
    for i in range(total_iters):
        # 获取下一组参数
        if i < len(initial_params):
            params = initial_params[i]
        else:
            params = np.array(opt.ask())
        
        # 参数合法性检查（限幅到边界）
        params = np.clip(params, low, high)
        
        # 运行测试并评分
        test_data = test_fn(params)
        score = _eval_all(test_data, dt)
        
        # 更新代理模型（skopt最小化，故取负）
        opt.tell(params.tolist(), -score)
        
        # 更新最优记录
        if score > best_score:
            improvement = (score - best_score) / (abs(best_score) + 1e-6)
            best_score = score
            best_params = params.copy()
            
            # 检查是否有显著改进（>1%）
            if improvement > 0.01:
                no_improve = 0
            else:
                no_improve += 1
        else:
            no_improve += 1
        
        # 早停检查（仅在BO阶段，初始阶段不早停）
        if no_improve >= early_stop and i >= len(initial_params):
            break
    
    return best_params