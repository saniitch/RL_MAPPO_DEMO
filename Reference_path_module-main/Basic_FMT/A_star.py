import numpy as np
import matplotlib.pyplot as plt
import myqueue
import myenv
import time
from utils import getDistance, cost, children, heuristic
from plot3D import visualization
roadDist = [np.sqrt(2), np.sqrt(3), 0, 1]
# 3D空间中 3^3=27个方向
allDirection = {(1, 0, 0): 1, (0, 1, 0): 1, (0, 0, 1): 1, \
                (-1, 0, 0): 1, (0, -1, 0): 1, (0, 0, -1): 1, \
                (1, 1, 0): roadDist[0], (1, 0, 1): roadDist[0], (0, 1, 1): roadDist[0], \
                (-1, -1, 0): roadDist[0], (-1, 0, -1): roadDist[0], (0, -1, -1): roadDist[0], \
                (1, -1, 0): roadDist[0], (-1, 1, 0): roadDist[0], (1, 0, -1): roadDist[0], \
                (-1, 0, 1): roadDist[0], (0, 1, -1): roadDist[0], (0, -1, 1): roadDist[0], \
                (1, 1, 1): roadDist[1], (-1, -1, -1): roadDist[1], \
                (1, -1, -1): roadDist[1], (-1, 1, -1): roadDist[1], (-1, -1, 1): roadDist[1], \
                (1, 1, -1): roadDist[1], (1, -1, 1): roadDist[1], (-1, 1, 1): roadDist[1]
                }


# f(n)=g(n)+h(n)
class wA_star(object):
  """
  weighted A* search-based path planning
  """

  def __init__(self, start,goal, resolution=0.5):
    """
    :param resolution: calculate the move range
    """
    self.direction = allDirection
    self.env = myenv.env(start,goal,resolution=resolution)
    self.start = tuple(start)
    self.goal = tuple(goal)

    self.g = {self.start: 0, self.goal: np.inf}
    self.x0, self.xt = self.start, self.goal
    self.parent = {}
    self.V = []
    self.done = False
    self.path = []
    self.index = 0

    self.CLOSED = set()
    self.OPEN = myqueue.MinheapPQ()  # [point, priority]
    self.OPEN.put(self.x0, self.g[self.x0] + heuristic(self, self.x0))
    self.lastpoint = self.x0

  def Run(self):
    '''calculate the value and get A* path'''
    xt = self.xt
    xi = self.x0
    while self.OPEN:
      xi = self.OPEN.get()
      if xi not in self.CLOSED:
        self.V.append(np.array(xi))
      self.CLOSED.add(xi)
      if getDistance(xi, xt) < self.env.resolution:  # reach the goal point
        break
      visualization(self)
      for xj in children(self, xi):
        if xj not in self.g.keys():
          self.g[xj] = np.inf
        else:
          pass
        a = self.g[xi] + cost(self, xi, xj)
        if a < self.g[xj]:
          self.g[xj] = a
          self.parent[xj] = xi
          self.OPEN.put(xj, a + 1 * heuristic(self, xj))
      if self.index % 100 == 0:
        print('{} number of node expanded'.format(str(len(self.V))))
      self.index = self.index + 1

    self.lastpoint=xi
    if self.lastpoint in self.CLOSED:
      self.done =True
      self.path=self.Path()


    return self.done


  def Path(self):
    '''get A* path'''
    path = []
    x = self.lastpoint
    start = self.x0
    while x != start:
      path.append([x, self.parent[x]])
      x = self.parent[x]
    # path = np.flip(path, axis=0)
    return path


if __name__ == '__main__':
  start=np.array([2.0, 2.0, 10.0])
  goal=np.array([6.0, 16.0, 0.0])
  A_star = wA_star(start,goal,0.5)
  start_time = time.time()
  A_star.Run()
  print('path:\t', A_star.Path())
  print('time:\t', time.time() - start_time)
