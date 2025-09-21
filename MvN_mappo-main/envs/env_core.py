import numpy as np
from envs.utils import calculate_all_distance, get_observation, get_reward_agent, get_reward_adversary, initial_pos, \
  dt2ned
from gym import spaces
from gym.utils import seeding
from envs.core import Agent, Adversary, ModelInput, ModelOutput, ModelInitiParam
import random
import ctypes
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class EnvCore(object):
  """
  # 环境中的智能体
  """

  def __init__(self):

    self.obs_dim = 9  # 设置智能体的观测维度 # set the observation dimension of agents
    self.action_dim = 3  # 设置智能体的动作维度，这里假定为一个五个维度的 # set the action dimension of agents, here set to a five-dimensional

    self.R = 6371e3  # 地球半径，单位m
    self.b = 10000e3  # 红方模型射程，单位m
    self.port_sendto_jiemian = 51002
    self.eposides = 0
    self.num_TF_success = 0
    self.num_jizhong_success = 0
    self.agents = []  # 红方无人机
    self.adversaries = []  # 蓝方无人机
    self.n_agent = 2  # 强化学习算法控制的无人机架数
    self.n_adversy = 2  # 强化学习算法控制的无人机架数

    self.dim_p = 3  # 世界维度
    self.attack_range = 50e3  # 攻击范围
    self.kill_range = 0.5e3  # 杀伤范围
    self.init_speed = 40

    self.action_space = []  # 动作空间
    self.observation_space = []  # 状态空间

    # 画图
    self.agents_pos = {}  # 记录红方飞机位置
    self.adversaries_pos = {}  # 记录蓝方飞机位置
    for i in range(self.n_agent):
      self.agents_pos[i]=[]
    for i in range(self.n_adversy):
      self.adversaries_pos[i]=[]

    for i in range(self.n_agent + self.n_adversy):
      # 设计动作空间（航迹偏角改变量、航迹倾角改变量,单位rad,速度，单位m/s）与观测空间
      self.psi_v_ch_max, self.psi_v_ch_min = 1.5, -1.5
      self.theta_v_ch_max, self.theta_v_ch_min = 1.5, -1.5
      self.V_ch_max, self.V_ch_min = 1, -1
      self.high_action = np.array([self.psi_v_ch_max, self.theta_v_ch_max, self.V_ch_max], dtype=np.float32)
      act_space = spaces.Box(low=-self.high_action, high=self.high_action, dtype=np.float32)
      self.action_space.append(act_space)
      self.observation_space.append(spaces.Box(low=-np.inf, high=+np.inf, shape=(9,), dtype=np.float32))
    # 在一般的gym仿真环境中，用于随机化初始智能体，保证算法每一次初始化的数据相同，用于算法的对比
    self.seed()
    self.so_UAV = ctypes.cdll.LoadLibrary(
      "C:/Users/23126/Desktop/无人机/code/light_mappo-main_v2/envs/Model_FixedWing_DLL.dll")
    # 函数接口声明
    self.so_UAV.modelInitialize_FixedWing.argtypes = [ctypes.c_int, ModelInitiParam]  # 控制编号， 初始化参数
    self.so_UAV.modelTerminate_FixedWing.argtypes = [ctypes.c_int]  # 控制编号
    self.so_UAV.modelOneStep_FixedWing.argtypes = [ctypes.c_int, ModelInput]  # 控制编号， 输入参数
    self.so_UAV.modelOneStep_FixedWing.restype = ModelOutput  # 输出参数

  def seed(self, seed=None):
    self.np_random, seed = seeding.np_random(seed)
    return [seed]

  # 重置环境
  def reset(self):
    '''
    输入：空
    输出：所有红方无人机的状态
    '''
    # 每次reset都重新画图
    self.eposides += 1
    self.position1 = [[] for i in range(self.n_agent)]
    self.position2 = [[] for i in range(self.n_adversy)]

    # 状态空间（全部红方无人机的状态空间）
    self.state = []

    # 加载模型（用相对路径好像有点问题）
    self.so_UAV = ctypes.cdll.LoadLibrary('C:/Users/23126/Desktop/无人机/code/light_mappo-main_v2/envs/Model_FixedWing_DLL.dll')

    # 函数接口声明
    self.so_UAV.modelInitialize_FixedWing.argtypes = [ctypes.c_int, ModelInitiParam]  # 控制编号， 初始化参数
    self.so_UAV.modelTerminate_FixedWing.argtypes = [ctypes.c_int]  # 控制编号
    self.so_UAV.modelOneStep_FixedWing.argtypes = [ctypes.c_int, ModelInput]  # 控制编号， 输入参数
    self.so_UAV.modelOneStep_FixedWing.restype = ModelOutput  # 输出参数

    # 创建红方无人机
    self.agents = [Agent(i) for i in range(1, self.n_agent + 1)]
    # 创建蓝方无人机
    self.adversaries = [Adversary(i + self.n_agent) for i in range(1, self.n_adversy + 1)]

    self.step_num = 0
    self.step_time = 0.01

    # 红方飞机位置初始化
    theta_v0 = self.np_random.uniform(-45, 45)
    psi_v0 = self.np_random.uniform(-45, 45)
    center = [random.uniform(1500, 2500), random.uniform(-500, 500), random.uniform(-1500, -500)]
    pos = initial_pos(self.n_agent, center)

    # 红方初始化参数
    for i, agent in enumerate(self.agents):
      # 初始化参数
      modelInitiParam_agent = agent.ModelInitiParam
      modelInitiParam_agent.lon_ref = 0
      modelInitiParam_agent.lat_ref = 0
      modelInitiParam_agent.alt_ref = 0
      modelInitiParam_agent.x_0 = pos[i][0]
      modelInitiParam_agent.y_0 = pos[i][1]
      modelInitiParam_agent.z_0 = pos[i][2]
      modelInitiParam_agent.pitch = theta_v0
      modelInitiParam_agent.yaw = psi_v0
      modelInitiParam_agent.gamma = 0
      modelInitiParam_agent.v_x_pre = self.init_speed
      modelInitiParam_agent.v_y_pre = 0
      modelInitiParam_agent.v_z_pre = 0
      modelInitiParam_agent.omega_x_pre = 0
      modelInitiParam_agent.omega_y_pre = 0
      modelInitiParam_agent.omega_z_pre = 0

      # 初始化输入
      modelInput_agent = agent.ModelInput
      modelInput_agent.simulation_time = 0.01
      modelInput_agent.model_id = i
      modelInput_agent.control_mode = 2
      modelInput_agent.V_c = self.init_speed
      modelInput_agent.theta_v_c = theta_v0
      modelInput_agent.psi_v_c = psi_v0

      # 设置模型的
      agent.p_pos = np.array([modelInitiParam_agent.x_0, modelInitiParam_agent.y_0, modelInitiParam_agent.z_0])

      # 弹体坐标转换成ned坐标
      v_ned = dt2ned(modelInitiParam_agent.v_x_pre, modelInitiParam_agent.pitch,
                     modelInitiParam_agent.yaw / 180 * np.pi)
      agent.p_vel = v_ned

      # 模型初始化
      self.so_UAV.modelInitialize_FixedWing(agent.Id, modelInitiParam_agent)
      for index in range(300):
        agent.ModelOutput = self.so_UAV.modelOneStep_FixedWing(agent.Id, agent.ModelInput)
      agent.p_pos = np.array([agent.ModelOutput.x_n, agent.ModelOutput.y_n, agent.ModelOutput.z_n])
      agent.p_vel = np.array([agent.ModelOutput.v_n, agent.ModelOutput.v_e, agent.ModelOutput.v_d])
      agent.psi_v = agent.ModelOutput.psi_v
      agent.theta_v = agent.ModelOutput.theta_v

    # 蓝方飞机位置初始化
    theta_v0 = self.np_random.uniform(-45, 45)
    psi_v0 = self.np_random.uniform(-45, 45)
    center = [random.uniform(1500, 2500), random.uniform(-500, 500), random.uniform(-1500, -500)]
    pos = initial_pos(self.n_agent, center)

    # yaw = random.uniform(-180,180)
    # 蓝方初始化
    for i, adversary in enumerate(self.adversaries):

      modelInitiParam_adversary = adversary.ModelInitiParam
      modelInitiParam_adversary.lon_ref = 0
      modelInitiParam_adversary.lat_ref = 0
      modelInitiParam_adversary.alt_ref = 0
      modelInitiParam_adversary.x_0 = pos[i][0]
      modelInitiParam_adversary.y_0 = pos[i][1]
      modelInitiParam_adversary.z_0 = pos[i][2]
      modelInitiParam_agent.pitch = theta_v0
      modelInitiParam_agent.yaw = psi_v0
      modelInitiParam_agent.gamma = 0
      modelInitiParam_adversary.v_x_pre = self.init_speed
      modelInitiParam_adversary.v_y_pre = 0
      modelInitiParam_adversary.v_z_pre = 0
      modelInitiParam_adversary.omega_x_pre = 0
      modelInitiParam_adversary.omega_y_pre = 0
      modelInitiParam_adversary.omega_z_pre = 0

      modelInput_agent = adversary.ModelInput
      modelInput_agent.simulation_time = 0.01
      modelInput_agent.model_id = i + self.n_agent
      modelInput_agent.control_mode = 2
      modelInput_agent.V_c = self.init_speed
      modelInput_agent.theta_v_c = theta_v0
      modelInput_agent.psi_v_c = psi_v0

      adversary.p_pos = np.array(
        [modelInitiParam_adversary.x_0, modelInitiParam_adversary.y_0, modelInitiParam_adversary.z_0])
      v_ned = dt2ned(modelInitiParam_adversary.v_x_pre, modelInitiParam_adversary.pitch,
                     modelInitiParam_adversary.yaw / 180 * np.pi)
      adversary.p_vel = v_ned
      adversary.yaw = modelInitiParam_adversary.yaw

      self.so_UAV.modelInitialize_FixedWing(adversary.Id, modelInitiParam_adversary)
      for index in range(300):
        adversary.ModelOutput = self.so_UAV.modelOneStep_FixedWing(adversary.Id, adversary.ModelInput)

      adversary.p_pos = np.array([adversary.ModelOutput.x_n, adversary.ModelOutput.y_n, adversary.ModelOutput.z_n])
      adversary.p_vel = np.array([adversary.ModelOutput.v_n, adversary.ModelOutput.v_e, adversary.ModelOutput.v_d])
      adversary.psi_v = adversary.ModelOutput.psi_v
      adversary.theta_v = adversary.ModelOutput.theta_v

    for i in range(self.n_agent):
      self.position1[i].append(self.agents[i].p_pos)

    for i in range(self.n_adversy):
      self.position2[i].append(self.adversaries[i].p_pos)

    for agent in self.agents:
      one_state = get_observation(agent, self.agents, self.adversaries)
      self.state.append(one_state)

    for adversary in self.adversaries:
      one_state = get_observation(adversary, self.agents, self.adversaries)
      self.state.append(one_state)

    return self.state

  def step(self, action_n):
    '''
    输入：算法输出的所有红方无人机的动作action_n=[action0,...,action_4]
    输出：state_n所有红方无人机的状态,reward_n所有红方无人机的奖励值,done_n动作是否完成,info_n其他信息
    '''
    state_n = []
    reward_n = []
    done_n = []
    info_n = {'n': []}

    # 每决策一次，机动次数加一
    self.step_num = self.step_num + 100
    self.simulation_time = self.step_num * self.step_time

    # psi_v:航迹偏角;theta_V:航迹倾角
    # 1.解析指令action
    for i, agent in enumerate(self.agents):
      # 获取动作，即航向控制的该变量
      psi_v_ch, theta_v_ch, V_ch = action_n[i]
      # 【1，2，3，4，5】

      agent.ModelInput.control_mode = 2
      agent.ModelInput.model_id = i

      agent.ModelInput.simulation_time = self.simulation_time
      # 算法每运行一次，模型运行十步
      for _ in range(100):
        agent.ModelInput.psi_v_c += psi_v_ch / 100
        if agent.ModelInput.psi_v_c > 180: agent.ModelInput.psi_v_c -= 360
        if agent.ModelInput.psi_v_c < -180: agent.ModelInput.psi_v_c += 360
        agent.ModelInput.theta_v_c = np.clip(agent.ModelInput.theta_v_c + theta_v_ch / 100, -15, 15)

        # agent.ModelInput.V_c = np.clip(agent.ModelInput.V_c + V_ch/100, 30, 40)

        agent.ModelOutput = self.so_UAV.modelOneStep_FixedWing(agent.Id, agent.ModelInput)
      # print(agent.ModelInput.V_c)
      agent.p_pos = np.array([agent.ModelOutput.x_n, agent.ModelOutput.y_n, agent.ModelOutput.z_n])
      agent.p_vel = np.array(
        [agent.ModelOutput.v_n, agent.ModelOutput.v_e, agent.ModelOutput.v_d])
      agent.psi_v = agent.ModelOutput.psi_v
      agent.theta_v = agent.ModelOutput.theta_v


    # 蓝方单步运行
    # 写蓝方的运动规则
    for i, adversary in enumerate(self.adversaries):

      psi_v_ch, theta_v_ch, V_ch = action_n[i + self.n_agent]

      # #蓝方策略：
      adversary.ModelInput.control_mode = 2
      adversary.ModelInput.model_id = i + self.n_agent
      adversary.ModelInput.simulation_time = self.simulation_time

      for _ in range(100):
        agent.ModelInput.psi_v_c += psi_v_ch / 100
        if agent.ModelInput.psi_v_c > 180: agent.ModelInput.psi_v_c -= 360
        if agent.ModelInput.psi_v_c < -180: agent.ModelInput.psi_v_c += 360
        adversary.ModelInput.theta_v_c = np.clip(adversary.ModelInput.theta_v_c + theta_v_ch / 100, -15, 15)

        # adversary.ModelInput.V_c = np.clip(adversary.ModelInput.V_c + V_ch/100, 30, 40)
        adversary.ModelOutput = self.so_UAV.modelOneStep_FixedWing(adversary.Id, adversary.ModelInput)
      # print('time:',self.simulation_time,'\t',i,'\t',adversary.p_pos [2])
      # 模型输出后，更新蓝方无人机的位置和速度
      adversary.p_pos = np.array([adversary.ModelOutput.x_n, adversary.ModelOutput.y_n, adversary.ModelOutput.z_n])
      adversary.p_vel = np.array(
        [adversary.ModelOutput.v_n, adversary.ModelOutput.v_e, adversary.ModelOutput.v_d])
      adversary.psi_v = adversary.ModelOutput.psi_v
      adversary.theta_v = adversary.ModelOutput.theta_v

    for i in range(self.n_agent):
      self.agents_pos[i].append(self.agents[i].p_pos)
      # print(i,'\t',self.agents[i].p_pos[1])

    for i in range(self.n_adversy):
      self.adversaries_pos[i].append(self.adversaries[i].p_pos)
      # print(i,'\t',self.adversaries_pos[i])



    # 计算状态
    for agent in self.agents:

      # 计算单个智能体的状态
      one_state = get_observation(agent, self.agents, self.adversaries)
      state_n.append(one_state)
      # 计算智能体的奖励值
      one_reward, skip = get_reward_agent(agent, self.agents, self.adversaries)
      reward_n.append(one_reward)
      # 判断一个episode是否结束
      if skip:
        done = True
      else:
        done = False
      done_n.append(done)
      info_n['n'].append({})

    for adversary in self.adversaries:
      # 计算单个智能体的状态
      one_state = get_observation(adversary, self.adversaries, self.agents)
      state_n.append(one_state)
      # 计算智能体的奖励值
      one_reward, skip = get_reward_adversary(adversary, self.agents, self.adversaries)
      reward_n.append(one_reward)
      # 判断一个episode是否结束
      if skip:
        done = True
      else:
        done = False
      done_n.append(done)
      info_n['n'].append({})

    return [state_n, reward_n, done_n, info_n]


  def render(self,cnt,episode):

    agents_pos, adversaries_pos = self.agents_pos, self.adversaries_pos
    # print('agent len:',np.asarray(agents_pos[0]).shape)
    fig = plt.figure()
    ax = plt.axes(projection='3d')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')


    # 绘制红方无人机的轨迹
    for i in range(self.n_agent):
      xs1, ys1, zs1 = [], [], []
      for p in range(len(agents_pos[i])):
        xs1.append(agents_pos[i][p][0])
        ys1.append(agents_pos[i][p][1])
        zs1.append(agents_pos[i][p][2])

      ax.plot(xs1, ys1, zs1, label='R_UAV#' + str(i + 1))
      ax.axis('auto')

    绘制蓝方无人机的轨迹
    for i in range(self.n_adversy):
      xs2, ys2, zs2 = [], [], []
      for p in range(len(adversaries_pos[i])):
        xs2.append(adversaries_pos[i][p][0])
        ys2.append(adversaries_pos[i][p][1])
        zs2.append(adversaries_pos[i][p][2])
      ax.plot(xs2, ys2, zs2, label='B_UAV#' + str(i + 1))
      print(i,'\n',zs2)
      ax.axis('auto')

    ax.legend(loc='upper left', bbox_to_anchor=(-0.1, 0.8, 0.2, 0.2))  # 设置图标位置
    plt.show()

    p1, p2 = [], []
    for pos1 in self.agents_pos[0]:
      p1.append([pos1[0], pos1[1], pos1[2]])
    for pos2 in self.agents_pos[1]:
      p2.append([pos2[0], pos2[1], pos2[2]])
    data_str1 = '\n'.join([' '.join(map(str, row)) for row in p1])
    data_str2 = '\n'.join([' '.join(map(str, row)) for row in p2])
    f = open("C:/Users/23126/Desktop/无人机/code/light_mappo-main_v2/position/position.txt", "w")
    f.write("start\n")
    f.write(data_str1)
    f.write("\nmid\n")
    f.write(data_str2)
    f.write("\nend\n")
    f.close()

    ax.set_aspect('auto')
    plt.gca().set_aspect('auto')
    plt.gca().invert_yaxis()

    if(episode>10):
        print('Saving ...')
        plt.savefig('C:/Users/23126/Desktop/无人机/code/light_mappo-main_v2/pic/image_agent_' + str(episode)+'_'+str(cnt) + '.png')

    plt.close()
