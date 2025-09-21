'''
定义输入输出接口，红方无人机Agent类和蓝方无人机Adversary类
'''

import numpy as np
import ctypes


# 模型输入格式
class ModelInput(ctypes.Structure):
    _fields_ = [
        ("simulation_time", ctypes.c_double),  # 系统仿真时间 （秒）
        ("model_id", ctypes.c_int),  # 运行id
        ("control_mode", ctypes.c_uint8),  # 控制模式：1 航点 / 2 航向 / 3 加速度、滚转角速度

        # 航点控制输入
        ("x_n_c", ctypes.c_double),  # 航点指令x坐标
        ("y_n_c", ctypes.c_double),  # 航点指令y坐标
        ("z_n_c", ctypes.c_double),  # 航点指令z坐标
        ("V_c", ctypes.c_double),  # 速度指令

        # 航向控制输入
        ("theta_v_c", ctypes.c_double),  # 速度倾角指令
        ("psi_v_c", ctypes.c_double),  # 速度偏角指令

        # 加速度、滚转角速度控制输入
        ("a_c", ctypes.c_double),  # 加速度指令
        ("omega_b_x_c", ctypes.c_double),  # 滚转角速度指令
    ]

# 初始化参数类型
class ModelInitiParam(ctypes.Structure):
    _fields_ = [
        ("lon_ref", ctypes.c_double),  # 参考点经度 （°）0
        ("lat_ref", ctypes.c_double),  # 参考点纬度 （°）0
        ("alt_ref", ctypes.c_double),  # 参考点高度 （m）0

        ("x_0", ctypes.c_double),  # ned系下初始位置x坐标 （m）
        ("y_0", ctypes.c_double),  # ned系下初始位置y坐标 （m）
        ("z_0", ctypes.c_double),  # ned系下初始位置z坐标 （m）

        ("pitch", ctypes.c_double),  # 初始俯仰角（°）0
        ("yaw", ctypes.c_double),  # 初始偏航角（°）随机
        ("gamma", ctypes.c_double),  # 初始滚转角（°）0

        ("v_x_pre", ctypes.c_double),  # 弹体坐标系下x方向初始速度（m/s）40
        ("v_y_pre", ctypes.c_double),  # 弹体坐标系下y方向初始速度（m/s）0
        ("v_z_pre", ctypes.c_double),  # 弹体坐标系下z方向初始速度（m/s）0

        ("omega_x_pre", ctypes.c_double),  # 弹体坐标系下x方向初始角速度（°/s） 0
        ("omega_y_pre", ctypes.c_double),  # 弹体坐标系下y方向初始角速度（°/s） 0
        ("omega_z_pre", ctypes.c_double),  # 弹体坐标系下z方向初始角速度（°/s） 0
    ]
#模型输出格式
class ModelOutput(ctypes.Structure):
    _fields_ = [
        ("simulation_time", ctypes.c_double),  # 系统仿真时间 （秒）
        ("model_time", ctypes.c_double),  # 模型运行时间 （秒）
        ("model_id", ctypes.c_int),  # 运行id
        ("state", ctypes.c_int),  # 飞行状态

        ("lon", ctypes.c_double),  # 经度（°）
        ("lat", ctypes.c_double),  # 纬度（°）
        ("alt", ctypes.c_double),  # 高度（m）

        ("x_n", ctypes.c_double),  # ned坐标系下位置x坐标 （m）
        ("y_n", ctypes.c_double),  # ned坐标系下位置y坐标 （m）
        ("z_n", ctypes.c_double),  # ned坐标系下位置z坐标 （m）

        ("pitch", ctypes.c_double),  # 俯仰角（°）
        ("yaw", ctypes.c_double),  # 偏航角（°）
        ("roll", ctypes.c_double),  # 滚转角（°）

        ("velocity", ctypes.c_double),  # 飞行速度（m/s）

        ("theta_v", ctypes.c_double),  # 弹道倾角（°）
        ("psi_v", ctypes.c_double),  # 弹道偏角（°）
        ("gamma_v", ctypes.c_double),  # 速度倾斜角（°）

        ("alpha", ctypes.c_double),  # 攻角（°）
        ("beta", ctypes.c_double),  # 侧滑角（°）

        ("v_n", ctypes.c_double),  # ned坐标系下n方向速度（m/s）
        ("v_e", ctypes.c_double),  # ned坐标系下n方向速度（m/s）
        ("v_d", ctypes.c_double),  # ned坐标系下n方向速度（m/s）
    ]


class Agent(ctypes.Structure):
    def __init__(self,i):
        # 设置一些用得到的agent属性，如速度，位置（此处为三维）等，方便计算state和reward。每次模型输出后更新这些属性>
        #ID
        self.Id=i
        # 位置
        self.p_pos = None
        # 速度
        self.p_vel = None
        # name
        self.name = ''
        #姿态
        self.p_pose = None
        # # 航向控制
        # self.V_c = None
        # self.psi_v_c = None
        # self.theta_v_c = None
        # 模型初始化
        self.ModelInitiParam = ModelInitiParam()
        # 模型输入
        self.ModelInput = ModelInput()
        # 模型输出
        self.ModelOutput = ModelOutput()


class Adversary(ctypes.Structure):
    def __init__(self,i):
        # 位置
        self.p_pos = None
        # ID
        self.Id = i
        # 速度
        self.p_vel = None
        # 体力
        self.hp=1
        # name
        self.name = ''
        #姿态
        self.p_pose = None
        #
        self.yaw = None
        # 模型初始化
        self.ModelInitiParam = ModelInitiParam()
        # 模型输入
        self.ModelInput = ModelInput()
        # 模型输出
        self.ModelOutput = ModelOutput()
