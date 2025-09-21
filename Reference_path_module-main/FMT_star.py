import numpy as np
import matplotlib.pyplot as plt
import time
import copy
import json

from myenv import env
from utils import sampleFree, isCollide,getDistance
from plot3D import set_axes_equal, draw_block_list, draw_Spheres, draw_obb, draw_line, make_transparent
from myqueue import MinheapPQ

record = {'time':0,'run_time':[],'expanded_node':[],'Path':[]}

class FMT_star:

  def __init__(self, start,goal,bias=0.0,radius=1, n=1000):
    self.bias=bias
    self.env = env(start,goal)
    # init start and goal
    # note that the xgoal could be a region since this algorithm is a multiquery method
    self.xinit, self.xgoal = tuple(self.env.start), tuple(self.env.goal)
    self.x0, self.xt = tuple(self.env.start), tuple(self.env.goal)  # used for sample free
    self.n = n  # number of samples
    self.radius = radius  # radius of the ball
    # self.radius = 40 * np.sqrt((np.log(self.n) / self.n))
    # sets
    self.Vopen, self.Vopen_queue, self.Vclosed, self.V, self.Vunvisited, self.c = self.initNodeSets()
    # make space for save
    self.neighbors = {}
    # additional
    self.done = True
    self.Path = []
    self.Parent = {}



  def generateSampleSet(self, n):
    V = set()
    #生成n个样本集
    for i in range(n):
      V.add(tuple(sampleFree(self)))
    # Vlist = list(V)
    # Varr = [list(i) for i in Vlist]
    return V

  def initNodeSets(self):
    # open set
    Vopen = {self.xinit}  # open set,开始只有Xinit
    # closed set
    closed = set()#开始空集
    # V, Vunvisited set
    V = self.generateSampleSet(self.n - 2)  # set of all nodes
    Vunvisited = copy.deepcopy(V)  # unvisited set
    Vunvisited.add(self.xgoal)
    V.add(self.xinit)
    V.add(self.xgoal)
    # initialize all cost to come at inf
    c = {node: np.inf for node in V}
    c[self.xinit] = 0
    # use a min heap to speed up
    Vopen_queue = MinheapPQ()
    Vopen_queue.put(self.xinit, c[self.xinit])  # priority organized as the cost to come
    return Vopen, Vopen_queue, closed, V, Vunvisited, c

  def Near(self, nodeset, node, rn):
    '''
    选node点的临近节点
    :param nodeset: 从中选取样本点
    :param node: 以该点为中心找临近点
    :param rn: 以r为半径的范围圆
    :return: 小于rn的临近节点集
    '''
    if node in self.neighbors:
      return self.neighbors[node]
    validnodes = {i for i in nodeset if getDistance(i, node) < rn}
    return validnodes

  def Save(self, V_associated, node):
    '''
    node节点的临近节点集存入neighbor={node:node_Nearset}中
    :param V_associated: node的临近节点集
    :param node: 搜索到的当前节点
    '''
    self.neighbors[node] = V_associated

  def path(self, z):
    path = []
    s = self.xgoal
    i = 0
    while s != self.xinit:
      path.append((s, self.Parent[s]))
      s = self.Parent[s]
      if i > self.n:
        break
      i += 1
    return path

  def Cost(self, x, y):
    # return getManDistance(x,y)
    return getDistance(x, y)

  def pickDirection(self,z):
    """
    select the basic direction and get value L for each direction
    :param z: current node
    :return: allDiection <dict>, L<float>
    """
    L=self.radius
    # 3D空间中 8+8+8+2=26个方向
    allDirection = {(1, 0, 0): L, (0, 1, 0): L, (0, 0, 1): L,
                    (-1, 0, 0): L, (0, -1, 0): L, (0, 0, -1): L,
                    (1, 1, 0): L, (1, 0, 1): L, (0, 1, 1): L,
                    (-1, -1, 0): L, (-1, 0, -1): L, (0, -1, -1): L,
                    (1, -1, 0): L, (-1, 1, 0): L, (1, 0, -1): L,
                    (-1, 0, 1): L, (0, 1, -1): L, (0, -1, 1): L,
                    (1, 1, 1): L, (-1, -1, -1): L,
                    (1, -1, -1): L, (-1, 1, -1): L, (-1, -1, 1): L,
                    (1, 1, -1): L, (1, -1, 1): L, (-1, 1, 1): L
                    }
    return allDirection,L

  def isUnexploredArea(self,Xvector,inv_pvec,l1):
    x=np.array(list(Xvector))

    l2=np.sqrt(x.dot(x))
    y=x.dot(inv_pvec)
    cosAngle=y/(l1*l2)
    Angle = np.arccos(cosAngle)*180/np.pi
    if Angle<90:
      return False
    else:
      return True

  def isPointGoal(self,Xvector,gvector,l1):
    x=np.array(Xvector)
    l2=np.sqrt(x.dot(x))
    y=x.dot(gvector)
    cosAngle=y/(l1*l2)
    Angle_hu = np.arccos(cosAngle)#弧度制
    Angle=Angle_hu*180/np.pi
    M2=0.5
    if Angle<60:
      return True, M2
    else:
      return False,M2


  def expectedDirection(self,z):
    """
    acquire direction expected based on node z
    :param z: current node
    :return: Ovector
    """
    Ndirect,L=self.pickDirection(z)
    # print('L：',L)
    #求p-z反向向量及模
    parent=self.Parent[z]
    inv_pvec=np.array([list(parent)[i]-list(z)[i] for i in range(3)])
    lzp=np.sqrt(inv_pvec.dot(inv_pvec))
    #求z-goal向量及摸
    gvector=np.array([list(self.xgoal)[i]-list(z)[i] for i in range(3)])
    lzg=np.sqrt(gvector.dot(gvector))

    for Xvector in Ndirect:
      # print('direction: ',Xvector)
      if self.isUnexploredArea(Xvector,inv_pvec,lzp):
        M1=1
        L=L+M1
      flag,M2=self.isPointGoal(Xvector,gvector,lzg)
      if flag:
        L=L+M2
      else:
        L=L-M2
      Ndirect[Xvector]=L
    # print(Ndirect)
    Ovector=max(Ndirect,key=lambda x:Ndirect[x])
    return Ovector

  def findDirection(self,Ovector,x,z):
    Odirect=np.array(list(Ovector))
    Xdirect=np.array([list(x)[i]-list(z)[i] for i in range(3)])
    l1=np.sqrt(Odirect.dot(Odirect))
    l2=np.sqrt(Xdirect.dot(Xdirect))
    y=Xdirect.dot(Odirect)
    cosAngle=y/(l1*l2)
    Angle_hu = np.arccos(cosAngle)#弧度制
    Angle=Angle_hu*180/np.pi
    M2=1
    if Angle<45:
      return M2
    else:
      return -M2

  def FMTrun(self):
    start_time = time.time()
    z = self.xinit # Xinit
    rn = self.radius
    Nz = self.Near(self.Vunvisited, z, rn) #获得z的临近节点集Nz
    # print(z)
    E = set() #边集
    self.Save(Nz, z) #将Nz的临近节点集存入neighbor中
    index = 0
    while z != self.xgoal:
      Vopen_new = set()
      Xnear = self.Near(self.Vunvisited, z, rn) # z=Xinit的临近集<dict>,
      # print(z)
      self.Save(Xnear, z)#存z的临近节点集

      # s=time.time()
      if z!=self.xinit:
        Ovector=self.expectedDirection(z)
        # print('Ovector: ',Ovector)
      # print(time.time()-s)
      # print(Xnear)
      for x in Xnear: #更新z的临近节点集的成本c
        #Ystep为了找x的在Vopen中最小成本节点，作为父节点
        Ynear = list(self.Near(self.Vopen, x, rn)) #求Vopen中x的临近节点集的list, 开始Vopen只有Xinit
        # print(Ynear)
        # print([self.c[y]  for y in Ynear])
        ymin = Ynear[np.argmin([self.c[y] + self.Cost(y, x) for y in Ynear])]  #对Ynear中节点计算求最小成本的节点
        # print(ymin)
        collide, _ = isCollide(self, ymin, x) #碰撞检测
        if not collide:

          E.add((ymin, x))  # straight line joining ymin and x is collision free
          Vopen_new.add(x)

          self.Parent[x] = z

          self.Vunvisited = self.Vunvisited.difference({x}) #获得Vunvisited-x的集合
          if z != self.xinit:
            Or=self.findDirection(Ovector,x,z)
            H=getDistance(self.xgoal,z)
            self.c[x] = self.c[ymin] + self.Cost(ymin, x)+H-Or  # estimated cost-to-arrive from xinit in tree T = (VopenUVclosed, E)
            # print('value H-Or:{}'.format(H-Or),'\tvalue c:{}'.format(self.c[x]))
          else:
            self.c[x] = self.c[ymin] + self.Cost(ymin, x)
      # update open set
      self.Vopen = self.Vopen.union(Vopen_new).difference({z}) #获得Vopen+Vopennew-z
      self.Vclosed.add(z)
      if len(self.Vopen) == 0:
        print('Failure')
        return
      index += 1
      # print(str(index) + ' node expanded')
      # self.visualization(index, E)
      # update current node
      Vopenlist = list(self.Vopen)
      z = Vopenlist[np.argmin([self.c[y] for y in self.Vopen])]
      # print('min Vz',min([self.c[y] for y in self.Vopen]))
      # print('z:',z)
    # creating the tree
    # T = (self.Vopen.union(self.Vclosed), E)
    self.done = True
    dif_time=time.time() - start_time
    # print('time:\t', dif_time)
    self.Path = self.path(z)
    record['time']=record['time']+1
    record['run_time'].append(dif_time)
    record['expanded_node'].append(index)
    record['Path'].append(self.Path)
    # self.visualization(index, E)
    # plt.show()
    # return self.path(z, T)

  def visualization(self, index, E):
    if index % 100 == 0 or self.done:
      Path = np.array(self.Path)
      start = self.env.start
      goal = self.env.goal
      edges = np.array(list(E))
      ax = plt.subplot(111, projection='3d')
      ax.view_init(elev=65., azim=60.)
      ax.dist = 15
      ax.clear()
      # drawing objects
      draw_Spheres(ax, self.env.balls)
      draw_block_list(ax, self.env.blocks)
      if self.env.OBB is not None:
        draw_obb(ax, self.env.OBB)
      draw_block_list(ax, np.array([self.env.boundary]), alpha=0)
      draw_line(ax, edges, visibility=0.75, color='g')
      draw_line(ax, Path, color='r')
      ax.plot(start[0:1], start[1:2], start[2:], 'go', markersize=7, markeredgecolor='k')
      ax.plot(goal[0:1], goal[1:2], goal[2:], 'ro', markersize=7, markeredgecolor='k')
      # Vlist = list(self.V)
      # Vlist = [list(i) for i in Vlist]
      # print(len(Vlist))
      # # print(Vlist)
      # x = []
      # y = []
      # z = []
      # for i in Vlist:
      #   x.append(i[0])
      #   y.append(i[1])
      #   z.append(i[2])
      # ax.scatter(x,y,z,c='r',marker='*')
      # adjust the aspect ratio
      set_axes_equal(ax)
      make_transparent(ax)
      ax.set_axis_off()
      plt.pause(0.0001)


if __name__ == '__main__':
    start = np.array([2.0, 2.0, 16.0])
    goal = np.array([6.0, 16.0, 0.0])
    epoch=50
    for i in range(epoch):
      A = FMT_star(start,goal,bias=0.3,radius=2.0, n=8000)
      A.FMTrun()
      print('epoch:',record['time'],'\trun_time:',record['run_time'][-1],'\npath:\t', A.Path)
    print('average time: {}'.format(1.0*sum(record['run_time'])/record['time']))
    print('average expanded nodes: {}'.format(1.0*sum(record['expanded_node'])/record['time']))

    with open('record.txt', mode='a', encoding='utf-8') as f:
        # 将dic dumps json 格式进行写入
        f.write(json.dumps(record, ensure_ascii=False))







