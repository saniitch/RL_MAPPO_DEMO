'''
定义一些常用的函数：计算单个智能体的state:get_observation，计算单个智能体的reward:get_reward，初始化飞机位置:initial_pos等
'''

import numpy as np
import ctypes
import random
import math

end = np.array([6000, 1000, -3000])
# 计算所有距离

def calculate_all_distance(agents,adversaries):
    '''
    输入：红方所有飞机，蓝方所有飞机
    输出：红方无人机到每架蓝方无人机的距离的升序序列
    '''
    all_dis=[]
    # 计算每架红方无人机到每架蓝方无人机的距离
    for agent in agents:
        for adversary in adversaries:
            dis=np.sqrt(np.sum(np.square(agent.p_pos - adversary.p_pos)))
            all_dis.append(dis)
    all_dis=sorted(all_dis)
    return all_dis

# 计算红方单架无人机到蓝方所有无人机的距离
def calculate_RB_distance(agent,adversaries):
    '''
        输入：红方单架飞机，蓝方所有飞机
        输出：红方单架无人机到蓝方所有无人机的距离的升序序列
        '''
    all_dis=[]
    for i,adversary in enumerate(adversaries):
        dis = np.sqrt(np.sum(np.square(agent.p_pos - adversary.p_pos)))
        # 记录是第几架无蓝方人机
        all_dis.append([i,dis])
    all_dis = sorted(all_dis,key=lambda x: x[1])
    return all_dis


# 计算我方单架无人机到我方其他无人机的距离
def calculate_RR_distance(agent, agents):
    '''
            输入：红方单架飞机，红方所有无人机
            输出：红方单架无人机到除自身外所有无人机的距离的升序序列
            '''
    all_dis = []
    for other in agents:
        if other is agent:continue
        dis = np.sqrt(np.sum(np.square(agent.p_pos - other.p_pos)))
        all_dis.append(dis)
    all_dis = sorted(all_dis)
    return all_dis

# 计算我方单架无人机到我方其他无人机的距离
def calculate_horizon_distance(agent):
    '''
    输入：红方单架飞机
    输出：红方单架飞机与地平线距离
    '''
    return agent.p_pos[2]

def get_observation(cur, agents, adverseries):
    '''
    输入：红方单架飞机，红方所有无人机，蓝方所有飞机
    输出：红方单架无人机的state(共57维，（9个相对位置，10个速度）*3)
    '''
    P_n_los = cur.p_pos-end
    x_n_los = P_n_los[0]
    y_n_los = P_n_los[1]
    z_n_los = P_n_los[2]
    v_x_n_tar = cur.p_vel[0]
    v_y_n_tar = cur.p_vel[1]
    v_z_n_tar = cur.p_vel[2]
    v_abs_self = cur.ModelOutput.velocity
    psi_v_self = cur.psi_v / 180 * np.pi
    theta_v_self = cur.theta_v / 180 * np.pi
    return np.array([x_n_los,
                     y_n_los,
                     z_n_los,
                     v_x_n_tar,
                     v_y_n_tar,
                     v_z_n_tar,
                     v_abs_self,
                     theta_v_self,
                     psi_v_self
                     ])

#
# def get_observation_(agent, agents, adverseries):
#     '''
#     输入：红方单架飞机，红方所有无人机，蓝方所有飞机
#     输出：红方单架无人机的state(共57维，（9个相对位置，10个速度）*3)
#     '''
#     vel = []
#     # 自身速度排在第一位
#     vel.append(agent.p_vel)
#     # 计算我方无人机与其他红方无人机的相对位置
#     other_pos = []
#
#     for other in agents:
#         if other is agent: continue
#         other_pos.append(other.p_pos - agent.p_pos)
#         vel.append(other.p_vel)
#     # 计算我方无人机与敌方无人机的相对位置
#     relative_pos = []
#     for adversary in adverseries:
#         relative_pos.append(adversary.p_pos - agent.p_pos)
#         vel.append(adversary.p_vel)
#     # 相对位置，速度，姿态
#     return np.concatenate(relative_pos + other_pos + vel )

def calculate_angle(agent_v, adversary_v, adversary_p, agent_p):
    v_agent2adversary = adversary_p - agent_p
    v_n = [ v/np.linalg.norm(v_agent2adversary) for v in v_agent2adversary]

    # agent_v_gt = algpa * v_n + adversary_v
    # ||agent_v_gt|| = MAX
    v_agent_max = 40
    a = v_n[0]**2 + v_n[1]**2 + v_n[2]**2
    b = 2*(adversary_v[0]*v_n[0] + adversary_v[1]*v_n[1] + adversary_v[2]*v_n[2])
    c = adversary_v[0]**2 + adversary_v[1]**2 + adversary_v[2]**2 - v_agent_max**2

    algpa = (-b+np.sqrt(b**2-4*a*c))/(2*a)

    if algpa > 0:
        agent_v_gt = np.array(algpa) * v_n + np.array(adversary_v)
        # print('@@@@', agent_v, adversary_v, adversary_p, agent_p)
        # print(algpa, agent_v_gt)
    else:
        print('@@@@', algpa)
        print('@@@@', a,b,c)
        print('@@@@', agent_v, adversary_v, adversary_p, agent_p)
        agent_v_gt = v_n

    #cos_theta1 = np.dot(agent_v, agent_v_gt) / (np.linalg.norm(agent_v) * np.linalg.norm(agent_v_gt))
    cos_theta1 = np.dot(agent_v, v_n) / (np.linalg.norm(agent_v) * np.linalg.norm(v_n))
    return cos_theta1

def calculate_angles(agent, adversaries):
    cos_theta_all = [calculate_angle(agent.p_vel, adversary.p_vel, adversary.p_pos, agent.p_pos) for adversary in adversaries]
    cos_theta_all.sort()
    # 当前agent和adversaries夹角cos_theta从大到小，夹角从小到大
    return cos_theta_all[::-1]

# 计算无人机到目标位置的距离
def calculate_target_point_distance(agent, target):
    dis = np.sqrt(np.sum(np.square(agent.p_pos - target)))
    return dis


def get_reward_agent(agent, agents, adverseries):
    '''
        输入：红方单架飞机，红方所有无人机，蓝方所有飞机
        输出：红方单架无人机的reward
        '''
    reward = 0
    # 计算与敌方距离的奖励
    #reward -= calculate_RB_distance(agent,adverseries)[0][1]/500 #以千米作为单位
    dis_agent = calculate_target_point_distance(agent, end)
    reward -= dis_agent / 100

    center = np.array([4000, 100, -1000])
    dis_c = calculate_target_point_distance(agent, center)
    if dis_c < 300:
        reward -= dis_c / 1000

    center = np.array([5000, 0, -2000])
    dis_c = calculate_target_point_distance(agent, center)
    if dis_c < 300:
        reward -= dis_c / 1000

    skip = False
    if dis_agent<100:
        skip = True
    # 计算与我方距离的奖励（防止碰撞）
    # dis = calculate_RR_distance(agent,agents)
    # if dis[0] <= 500:
    #     reward -=10

    # 1, 0, -1
    # 0, 90, 180
    # 计算当前agent和adverseries的夹角的集合，夹角cos_theta从大到小，夹角从小到大
    # cos_theta_all = calculate_angles(agent, adverseries)
    # reward += 10 * (cos_theta_all[0]-0.9)


    # 计算z轴边界的奖励
    # dis_horizon = calculate_horizon_distance(agent)
    # if dis_horizon >= -50:
    #     reward -= 100

    # 击伤或击毁敌方无人机奖励
    # dis = calculate_RB_distance(agent,adverseries)
    # if dis[0][1] <= 200:
    #     reward += 2
    #     adverseries[dis[0][0]].hp-=1
        # if adverseries[dis[0][0]].hp<=0: #判定为击落
        #     # 被击落则移除无人机
        #     # adverseries.pop(dis[0][0])
        #     reward += 2
    return [reward],skip

def get_reward_adversary(adversary, agents, adverseries):
    reward = 0
    # 计算与敌方距离的奖励
    #reward += calculate_RB_distance(adversary,adverseries)[0][1]/500 #以千米作为单位
    dis_agent = calculate_target_point_distance(adversary, end)
    reward -= dis_agent/100

    center = np.array([4000, 100, -1000])
    dis_c = calculate_target_point_distance(adversary, center)
    if dis_c < 300:
        reward -= dis_c / 1000

    center = np.array([5000, 0, -2000])
    dis_c = calculate_target_point_distance(adversary, center)
    if dis_c < 300:
        reward -= dis_c / 1000


    skip = False
    if dis_agent<100:
        skip = True


    # 计算z轴边界的奖励
    # dis_horizon = calculate_horizon_distance(adversary)
    # if dis_horizon >= -50:
    #     reward -= 100

    # 击伤或击毁敌方无人机奖励
    # dis = calculate_RB_distance(adversary,adverseries)
    # if dis[0][1] <= 200:
    #     reward -= 2
    #     adverseries[dis[0][0]].hp-=1
    return [reward], skip


def random_pos(n ,center ):
    pos = []
    # 初始化五架飞机位置：随机生成一个中心点center，在center的周围随机生成无人机
    for i in range(n):
        x = random.uniform(center[0] - 500, center[0] + 500)
        y = random.uniform(center[1] - 500, center[1] + 500)
        z = random.uniform(center[2] - 50, center[2] + 50)
        pos.append(np.array([x,y,z]))
    return np.array(pos)

# 飞机位置初始化
def initial_pos( n ,center ):
    pos = random_pos(n,center)
    for i in range(n):
        for j in range(i+1,n):
            # 如果初始化有两架飞机的位置小于500米（小于防碰撞的安全距离），则重新初始化
            if math.sqrt(pow(pos[i][0]-pos[j][0],2)+pow(pos[i][1]-pos[j][1],2)+pow(pos[i][2]-pos[j][2],2))<500:
                pos=random_pos(n,center)
    return pos

# 弹体坐标转换成ned坐标
def dt2ned(v_pre ,pitch ,yaw):
    v_n = v_pre*np.cos(pitch)*np.cos(yaw)
    v_e = v_pre*np.cos(pitch)*np.sin(yaw)
    v_d = -v_pre*np.sin(pitch)
    v_ned = np.array([v_n,v_e,v_d])
    return v_ned

# x=np.array([1,2,3])
# y=np.array([2,3,4])
# print(math.dist(x,y))




